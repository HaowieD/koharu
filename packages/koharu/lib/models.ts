import type { Detector, Inpainter, Model, Recognizer } from '@koharu/ipc/protocol'

/** The pipeline's models by id, as the backend names them; product names stay untranslated. */
export const detectors: Record<Detector, string> = {
  'koharu-layout-highres': 'Koharu Layout HighRes',
}

export const recognizers: Record<Recognizer, string> = {
  'hayai-ocr': 'Hayai OCR',
  'paddle-ocr-vl': 'PaddleOCR-VL',
}

export const inpainters: Record<Inpainter, string> = {
  lama: 'LaMa',
  'flux3-klein': 'FLUX.3 Klein',
  'qwen-image': 'Qwen-Image 2.1 Turbo',
  'qwen-image-uncensored': 'Qwen-Image 2.1 Uncensored',
  'ideogram-4.6': 'Ideogram 4.6 dev',
}

/** Off, then rig's portable reasoning levels, lowest first, as the settings write them. */
export const REASONING = ['off', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'] as const

/** A reference without its quantization, as a local model keeps one after a colon
 * (`koharu/muse-glimmer-1.5-30b:IQ4_XS`), which the list's references don't. */
export function baseReference(reference: string): string {
  return reference.split(':', 1)[0] ?? reference
}

/** Whether a listed model is the one a reference names, ignoring a quantization. */
export function matchesReference(model: Model, reference: string | null | undefined): boolean {
  return !!reference && baseReference(model.reference) === baseReference(reference)
}

/** A model's name, or its reference when the list doesn't have it. */
export function modelName(models: Model[], reference: string | null | undefined): string {
  if (!reference) return ''
  return models.find((model) => matchesReference(model, reference))?.name ?? reference
}

/** A model's vendor, from its `vendor/model` reference. */
export function vendorOf(reference: string): string {
  return reference.split('/', 1)[0] ?? reference
}
