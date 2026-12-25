//! A chapter's summary in its source language, read before its pages are
//! translated, so each page's turn knows the plot and the names that come
//! later. The summary is one call over the chapter's recognized texts, in
//! page order, and is kept in the project's conversation until the source
//! text changes. A chapter too long for one call is summarized part by
//! part and the parts are merged, each in the source language.

use std::{
    collections::{HashMap, hash_map::DefaultHasher},
    hash::{Hash, Hasher},
};

use anyhow::{Result, ensure};
use icu_locale_core::LanguageIdentifier;
use indoc::formatdoc;
use koharu_llm::rig::{completion::Message, driver::DynModel, operation::Completion};
use koharu_scene::PageId;
use tokio_util::sync::CancellationToken;

use super::{Conversation, model, name};
use crate::{
    PipelineConfig,
    stages::{Member, Stopped, Task, chapter_context_key},
};

/// The chapter's summary, once read, with the fingerprint of what it was
/// read from, so a re-recognition that changed the text re-reads it.
#[derive(Clone)]
pub(super) struct ChapterContext {
    pub(super) fingerprint: u64,
    pub(super) summary: String,
}

/// The chapter's summary in its source language, when chapter context is
/// on and the run works on whole pages; `None` when it is off, the run is
/// on blocks, or fewer than two pages hold text. A summary the conversation
/// already holds for the same source text is reused.
pub(super) async fn ensure(
    task: &Task,
    config: &PipelineConfig,
    pages: &[PageId],
    member: &Member,
    conversation: &mut Conversation,
) -> Result<Option<String>> {
    let translator = &config.translator;
    if !translator.chapter_context || member.blocks.is_some() || pages.len() < 2 {
        return Ok(None);
    }
    let reference = translator
        .chapter_context_model
        .as_deref()
        .map(str::trim)
        .filter(|reference| !reference.is_empty())
        .unwrap_or(&translator.model)
        .to_owned();
    let (pages, read) = (pages.to_vec(), member.clone());
    let (chapter, language) = tokio::task::spawn_blocking(move || collect(&pages, &read)).await??;
    if chapter.len() < 2 {
        return Ok(None);
    }
    let fingerprint = fingerprint(&chapter, &reference);
    if let Some(cached) = &conversation.chapter_context
        && cached.fingerprint == fingerprint
    {
        return Ok(Some(cached.summary.clone()));
    }
    let model = match chapter_context_key(config) {
        // A local model loads on the GPU thread, as the translator's does;
        // the summary reads text only, so it takes no projector.
        Some(key) => {
            let reference = reference.clone();
            task.inference(&[member], move |models| {
                let model = models.get(&key, |_| model::load(&reference, false))?;
                Ok(DynModel::clone(model))
            })
            .await?
        }
        None => conversation.hosted_model(&reference, false).await?,
    };
    let summary = generate(&model, &chapter, language.as_ref(), &member.cancel).await?;
    ensure!(
        !summary.trim().is_empty(),
        "the chapter summary came back blank"
    );
    conversation.chapter_context = Some(ChapterContext {
        fingerprint,
        summary: summary.clone(),
    });
    Ok(Some(summary))
}

/// The run's pages' texts, in run order, each page's in reading order, and
/// the source language most of the blocks name; pages with no text are
/// left out. Locked blocks are left out, as a page's turn leaves them.
fn collect(
    pages: &[PageId],
    member: &Member,
) -> Result<(Vec<Vec<String>>, Option<LanguageIdentifier>)> {
    let project = member.session.lock().project();
    let mut languages: HashMap<String, (LanguageIdentifier, usize)> = HashMap::new();
    let mut chapter = Vec::new();
    for &page in pages {
        let mut texts = Vec::new();
        for (id, block) in project.blocks(page).unwrap_or_default() {
            if project.locked_at(id).is_some() {
                continue;
            }
            let language = &block.source.language;
            if *language != LanguageIdentifier::UNKNOWN {
                languages
                    .entry(language.to_string())
                    .and_modify(|(_, count)| *count += 1)
                    .or_insert((language.clone(), 1));
            }
            let text = block.source.content.text();
            if !text.trim().is_empty() {
                texts.push(text);
            }
        }
        if !texts.is_empty() {
            chapter.push(texts);
        }
    }
    let language = languages
        .into_values()
        .max_by_key(|(_, count)| *count)
        .map(|(language, _)| language);
    Ok((chapter, language))
}

/// What a summary was read from: the reference that wrote it and every
/// text it read, in order.
fn fingerprint(chapter: &[Vec<String>], reference: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    reference.hash(&mut hasher);
    for page in chapter {
        page.len().hash(&mut hasher);
        for text in page {
            text.hash(&mut hasher);
        }
    }
    hasher.finish()
}

/// The chapter's summary, part by part and merged when one call won't hold
/// it. A model with no known limit is asked once, as a request that fits
/// is never refused for length.
async fn generate(
    model: &DynModel<Completion>,
    chapter: &[Vec<String>],
    language: Option<&LanguageIdentifier>,
    cancel: &CancellationToken,
) -> Result<String> {
    let Some(limit) = model.spec().and_then(|spec| spec.input_limit()) else {
        return summarize(model, chapter, language, false, cancel).await;
    };
    let whole = transcript(chapter);
    if estimate(&whole) <= u64::from(limit) * 3 / 5 {
        return summarize(model, chapter, language, false, cancel).await;
    }
    // Each part holds about two fifths of the window, leaving the rest for
    // the reply and the prompt; a page that alone exceeds it goes alone.
    let budget = (u64::from(limit) * 2 / 5).max(1);
    let mut parts: Vec<Vec<Vec<String>>> = Vec::new();
    let mut part: Vec<Vec<String>> = Vec::new();
    for page in chapter {
        if !part.is_empty()
            && estimate(&transcript(&part)) + estimate(&transcript(std::slice::from_ref(page)))
                > budget
        {
            parts.push(std::mem::take(&mut part));
        }
        part.push(page.clone());
    }
    if !part.is_empty() {
        parts.push(part);
    }
    let mut summaries = Vec::new();
    for part in &parts {
        summaries.push(summarize(model, part, language, true, cancel).await?);
    }
    let merged = summaries.join("\n\n");
    ask(model, &merge_prompt(language)?, merged, cancel).await
}

/// One part's summary, or the whole chapter's when it fits one call.
async fn summarize(
    model: &DynModel<Completion>,
    chapter: &[Vec<String>],
    language: Option<&LanguageIdentifier>,
    part: bool,
    cancel: &CancellationToken,
) -> Result<String> {
    ask(
        model,
        &summary_prompt(language, part)?,
        transcript(chapter),
        cancel,
    )
    .await
}

/// The chapter's texts as a transcript, a page's numbered in reading order.
fn transcript(chapter: &[Vec<String>]) -> String {
    let mut transcript = String::new();
    for (index, page) in chapter.iter().enumerate() {
        if index > 0 {
            transcript.push('\n');
        }
        transcript.push_str(&format!("--- Page {} ---\n", index + 1));
        for (number, text) in page.iter().enumerate() {
            transcript.push_str(&format!("{}. {}\n", number + 1, text));
        }
    }
    transcript.trim_end().to_owned()
}

/// How many tokens rig estimates `text` at.
fn estimate(text: &str) -> u64 {
    koharu_llm::estimate_tokens(&[Message::user(text.to_owned())])
}

/// The prompt that writes a summary, in the source language only.
fn summary_prompt(language: Option<&LanguageIdentifier>, part: bool) -> Result<String> {
    let language = language_name(language);
    let scope = if part {
        "part of a manga chapter"
    } else {
        "a manga chapter"
    };
    Ok(formatdoc! {"
        You are reading {scope} in {language}. Read the text below, in page order, and write a summary of it in {language} only: do not translate it into any other language.

        Cover what happens, in order; who the characters are and how they relate; names, titles and terms exactly as written; the tone and setting; and anything left unresolved. Keep proper names in their original spelling, and do not invent events or characters that are not in the text. Output only the summary.",
        scope = scope,
        language = language,
    })
}

/// The prompt that merges part summaries into one chapter summary.
fn merge_prompt(language: Option<&LanguageIdentifier>) -> Result<String> {
    let language = language_name(language);
    Ok(formatdoc! {"
        You are combining summaries of parts of one manga chapter, in order. Write one summary of the whole chapter in {language} only: do not translate it into any other language.

        Keep the order, the characters' names and relationships, and the terms exactly as the summaries give them. Do not invent events or characters that are not in the summaries. Output only the summary.",
        language = language,
    })
}

/// The source language's English name, its tag when CLDR doesn't name it,
/// or the language the text is written in when no block names one.
fn language_name(language: Option<&LanguageIdentifier>) -> String {
    language
        .and_then(|language| name(language).ok().or_else(|| Some(language.to_string())))
        .unwrap_or_else(|| "the language the text is written in".to_owned())
}

/// One call, stopped with the run.
async fn ask(
    model: &DynModel<Completion>,
    system: &str,
    user: String,
    cancel: &CancellationToken,
) -> Result<String> {
    tokio::select! {
        biased;
        () = cancel.cancelled() => Err(Stopped.into()),
        result = ask_once(model, system, user) => result,
    }
}

async fn ask_once(model: &DynModel<Completion>, system: &str, user: String) -> Result<String> {
    let agent = koharu_llm::AgentBuilder::new(model.clone())
        .preamble(system)
        .build();
    let response = agent.prompt(Message::user(user)).await?;
    Ok(response.output())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transcript_numbers_each_page_in_reading_order() {
        let chapter = vec![
            vec!["First.".to_owned(), "Second.".to_owned()],
            vec!["Third.".to_owned()],
        ];
        assert_eq!(
            transcript(&chapter),
            "--- Page 1 ---\n1. First.\n2. Second.\n\n--- Page 2 ---\n1. Third."
        );
    }

    #[test]
    fn fingerprint_moves_when_a_text_changes() {
        let chapter = vec![vec!["First.".to_owned()]];
        let changed = vec![vec!["Changed.".to_owned()]];
        assert_eq!(
            fingerprint(&chapter, "koharu/test"),
            fingerprint(&chapter, "koharu/test")
        );
        assert_ne!(
            fingerprint(&chapter, "koharu/test"),
            fingerprint(&changed, "koharu/test")
        );
        assert_ne!(
            fingerprint(&chapter, "koharu/test"),
            fingerprint(&chapter, "koharu/other")
        );
    }

    #[test]
    fn summary_prompt_writes_in_the_source_language_only() {
        let prompt = summary_prompt(Some(&icu_locale_core::langid!("ja")), false)
            .expect("CLDR names Japanese");
        assert!(prompt.contains("Japanese"));
        assert!(prompt.contains("do not translate it into any other language"));
        assert!(prompt.contains("in Japanese only"));
    }
}
