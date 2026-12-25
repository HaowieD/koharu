use std::{
    ffi::OsStr,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use backon::Retryable;
use hf_hub::{
    HFClient, HFError, RepoType, RepoTypeAny,
    progress::{DownloadEvent, ProgressEvent, ProgressHandler},
};
use tokio::sync::OnceCell;

use crate::{
    store,
    transfer::{self, Activity, BACKOFF, USER_AGENT},
};

/// A Hugging Face model or dataset at a pinned commit.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Repository {
    kind: RepoTypeAny,
    id: &'static str,
    commit: &'static str,
}

impl Repository {
    #[must_use]
    pub const fn model(id: &'static str, commit: &'static str) -> Self {
        Self::pinned(RepoTypeAny::Model, id, commit)
    }

    #[must_use]
    pub const fn dataset(id: &'static str, commit: &'static str) -> Self {
        Self::pinned(RepoTypeAny::Dataset, id, commit)
    }

    /// A repository is pinned only by a full commit hash, which a constant
    /// checks as it builds.
    const fn pinned(kind: RepoTypeAny, id: &'static str, commit: &'static str) -> Self {
        let hash = commit.as_bytes();
        assert!(hash.len() == 40, "a commit hash has 40 digits");
        let mut index = 0;
        while index < hash.len() {
            assert!(
                hash[index].is_ascii_hexdigit(),
                "a commit hash is hexadecimal"
            );
            index += 1;
        }
        Self { kind, id, commit }
    }

    /// The paths of the files `names` names, in the same order. A file the
    /// user already has in their own models directory is used as it stands;
    /// any other is fetched first if the store doesn't have it, files
    /// transferring one after another.
    #[tracing::instrument(skip_all, fields(repository = self.id))]
    pub async fn resolve<const N: usize>(&self, names: [&str; N]) -> Result<[PathBuf; N]> {
        let mut paths = Vec::with_capacity(N);
        for name in names {
            if let Some(local) = self.find_local(name) {
                tracing::info!(path = %local.display(), "using a local model file");
                paths.push(local);
                continue;
            }
            let path = self.path(name);
            store::put(
                &path,
                path.clone(),
                |path| path.is_file(),
                |folder| self.fetch(name, folder),
            )
            .await?;
            paths.push(path);
        }
        Ok(paths.try_into().expect("one path per name"))
    }

    /// Whether the file `name` is ready, in the user's models directory or
    /// the store, without going over the network.
    #[must_use]
    pub fn exists(&self, name: &str) -> bool {
        self.find_local(name).is_some() || self.path(name).is_file()
    }

    /// A file the user already has, by its name, in their models directory,
    /// such as Unsloth's Hugging Face cache; none when they set no
    /// directory, or it holds no such file.
    fn find_local(&self, name: &str) -> Option<PathBuf> {
        let root = local_root()?;
        let file_name = Path::new(name).file_name()?;
        // The repository's own folder first, as a Hugging Face cache keeps
        // one, then the whole directory.
        let repo_folder = root.join(format!("models--{}", self.id.replace(['/', '\\'], "--")));
        for folder in [repo_folder, root] {
            if let Some(found) = find_named(&folder, file_name, 0) {
                return Some(found);
            }
        }
        None
    }

    /// Fetches `name` into `folder` through the Hub's client and returns where
    /// it put it. The client's local-folder download follows the Hub's
    /// redirect before it reads the Xet hash on it, so it never takes Xet's
    /// chunks: the file comes as one plain stream, which starts over when it
    /// breaks off.
    async fn fetch(&self, name: &str, folder: PathBuf) -> Result<PathBuf> {
        let (owner, repository) = hf_hub::split_id(self.id);
        let activity = Arc::new(Activity::start(name.rsplit('/').next().unwrap_or(name)));
        let fetched = (|| async {
            Ok(client()
                .await?
                .repository(self.kind, owner, repository)
                .download_file()
                .filename(name)
                .revision(self.commit)
                .local_dir(folder.clone())
                .progress(Arc::clone(&activity))
                .send()
                .await?)
        })
        .retry(BACKOFF)
        .when(broke_off)
        .notify(|error, delay| tracing::warn!(?delay, "retrying {name}: {error:#}"))
        .await;
        activity.finish(fetched)
    }

    fn path(&self, name: &str) -> PathBuf {
        store::root()
            .join("huggingface")
            .join(self.kind.plural())
            .join(self.id.replace(['/', '\\'], "--"))
            .join("snapshots")
            .join(self.commit)
            .join(name)
    }
}

/// Whether a file broke off on its way: the client retries the request for a
/// file, but not what comes of it.
fn broke_off(error: &anyhow::Error) -> bool {
    matches!(
        error.downcast_ref(),
        Some(HFError::Request { source, .. }) if source.is_decode()
    )
}

/// The Hub's client, over the transfers' own. Files go to the store, not the
/// Hub's own cache.
async fn client() -> Result<&'static HFClient> {
    static CLIENT: OnceCell<HFClient> = OnceCell::const_new();
    CLIENT
        .get_or_try_init(|| async {
            HFClient::builder()
                .client(transfer::client().await?.clone())
                // The client sends it already; the Hub's own client for
                // redirects takes it from here.
                .user_agent(USER_AGENT)
                .cache_enabled(false)
                // It waits half a second before it asks again, then one, and so
                // on to eight, each cut short at random.
                .retry_base_delay(Duration::from_millis(250))
                .build()
                .context("couldn't build the Hugging Face client")
        })
        .await
}

/// The user's own models, in `config.toml`'s `[models]` table: a folder
/// holding the GGUFs they downloaded themselves, such as Unsloth's Hugging
/// Face cache, which Koharu uses before its own store. `KOHARU_MODELS_DIR`
/// overrides it, for a launch that sets it.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct ModelsConfig {
    /// The folder, or none to use only the store.
    pub dir: Option<String>,
}

impl koharu_config::Section for ModelsConfig {
    const NAME: &'static str = "models";
}

fn local_root() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("KOHARU_MODELS_DIR") {
        if !dir.is_empty() {
            return Some(PathBuf::from(dir));
        }
    }
    koharu_config::get::<ModelsConfig>()
        .ok()
        .and_then(|config| config.dir)
        .filter(|dir| !dir.is_empty())
        .map(PathBuf::from)
}

/// The first file named `file_name` under `folder`, following symlinks, as
/// a Hugging Face cache keeps its files as symlinks into `blobs`, which is
/// skipped along with hidden folders; none past six folders deep.
fn find_named(folder: &Path, file_name: &OsStr, depth: usize) -> Option<PathBuf> {
    if depth > 6 {
        return None;
    }
    for entry in fs_err::read_dir(folder).ok()? {
        let Ok(entry) = entry else { continue };
        let path = entry.path();
        if entry.file_name() == file_name && is_real_file(&path) {
            return Some(path);
        }
        if entry.file_type().is_ok_and(|kind| kind.is_dir())
            && entry.file_name() != "blobs"
            && !entry.file_name().to_string_lossy().starts_with('.')
        {
            if let Some(found) = find_named(&path, file_name, depth + 1) {
                return Some(found);
            }
        }
    }
    None
}

/// A file that holds bytes, following symlinks; a zero-byte one is an
/// unfinished download, not a model.
fn is_real_file(path: &Path) -> bool {
    fs_err::metadata(path).is_ok_and(|metadata| metadata.is_file() && metadata.len() > 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn unique_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir()
            .join(format!("koharu-models-test-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn find_local_finds_a_hub_cache_file() {
        let root = unique_dir("hub");
        let snapshot = root
            .join("models--unsloth--Muse-Glimmer-1.5-30B-GGUF")
            .join("snapshots")
            .join("abc");
        fs::create_dir_all(&snapshot).unwrap();
        fs::write(snapshot.join("Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf"), b"gguf").unwrap();
        // A zero-byte file, as an unfinished download leaves, is not a model.
        fs::write(snapshot.join("mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"), b"").unwrap();
        unsafe { std::env::set_var("KOHARU_MODELS_DIR", &root) };
        let repo = Repository::model(
            "unsloth/Muse-Glimmer-1.5-30B-GGUF",
            "1491ead86f7115fd71108463163dbe4382e749d1",
        );
        assert_eq!(
            repo.find_local("Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf"),
            Some(snapshot.join("Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf"))
        );
        assert_eq!(repo.find_local("mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"), None);
        unsafe { std::env::remove_var("KOHARU_MODELS_DIR") };
        let _ = fs::remove_dir_all(&root);
    }
}

impl ProgressHandler for Activity {
    fn on_progress(&self, event: &ProgressEvent) {
        let ProgressEvent::Download(event) = event else {
            return;
        };
        match event {
            DownloadEvent::Start { total_bytes, .. } => self.progress(0, *total_bytes),
            DownloadEvent::Progress { files } => {
                for file in files {
                    self.progress(file.bytes_completed, file.total_bytes);
                }
            }
            DownloadEvent::AggregateProgress {
                bytes_completed,
                total_bytes,
                ..
            } => self.progress(*bytes_completed, *total_bytes),
            DownloadEvent::Complete => {}
        }
    }
}
