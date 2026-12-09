// The shapes of the data the backend sends. Field names match the JSON exactly.

export type Line = {
  id: string
  bbox: number[] // [x, y, width, height] in pixels of the prepared page image
  text: string
  original_text: string // what the model (or the PDF) produced, after the post-OCR corrector
  ocr_text: string | null // OCR's text before the corrector; null when no correction ran
  score: number | null
  source: 'manual' | 'auto' | 'pdf' | 'pdf-checkbox'
  ocr_model: string | null
  corrected: boolean // a person changed the text
  stale: boolean // the box was moved after its text was read
}

export type Page = {
  id: string
  number: number
  width: number
  height: number
  revision: number
  has_pdf_text: boolean | null // null: not a PDF page
  lines: Line[]
}

export type LiniaDocument = {
  id: string
  name: string
  created_at: string
  pages: Page[]
}

export type DocumentSummary = {
  id: string
  name: string
  created_at: string
  page_count: number
}

export type ModelStatus = 'offline' | 'unloaded' | 'loading' | 'ready' | 'error'

export type Model = {
  id: string
  name: string
  kind: 'detector' | 'ocr'
  url: string
  status: ModelStatus
  message: string
  remote: boolean // the service runs on another machine
  photometric: boolean // a detector that gets the team's image preprocessing
}

export type JobAction = 'detect' | 'recognize' | 'pipeline' | 'auto'

export type Job = {
  id: string
  document_id: string
  action: JobAction
  status: 'queued' | 'running' | 'done' | 'error'
  stage: string
  completed: number
  total: number
  page_number: number | null
  error: string | null // for a done job: a note about skipped pages
}

export type JobRequest = {
  action: JobAction
  detector_id?: string | null
  ocr_id?: string | null
  page_ids?: string[]
  line_ids?: string[]
  overwrite_corrected?: boolean
  replace_existing?: boolean
  allow_remote?: boolean
  postprocess?: boolean // correct the OCR text with the post-OCR corrector
  photometric?: boolean // false: the detector gets the plain page
}

export type CorrectorStatus = {
  available: boolean
  message: string
}

// One line as the backend expects it when saving a page (id null = a new line).
export type LineEdit = {
  id: string | null
  bbox: number[]
  text: string
}

export type CropItem = {
  line_id: string
  text: string
}

export type Stage = 'original' | 'prepared' | 'detector_input' | 'boxes'
