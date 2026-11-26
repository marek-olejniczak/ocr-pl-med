export type Bbox = [number, number, number, number]

export interface Line {
  id: string
  bbox: Bbox
  text: string
  original_text: string
  score: number | null
  source: string
  corrected: boolean
  stale: boolean
}

export type LineInput = Pick<Line, 'bbox' | 'text'> & { id?: string }
export interface Page {
  id: string
  number: number
  width: number
  height: number
  revision: number
  lines: Line[]
  has_pdf_text?: boolean
}

export interface Document {
  id: string
  name: string
  created_at: string
  pages: Page[]
}

export interface DocumentSummary {
  id: string
  name: string
  page_count: number
}

export interface Model {
  id: string
  name: string
  kind: 'detector' | 'ocr'
  url: string
  status: 'offline' | 'unloaded' | 'loading' | 'ready' | 'error'
  remote: boolean
  message: string
}

export interface Job {
  id: string
  status: 'queued' | 'running' | 'done' | 'error'
  stage: string
  total: number
  completed: number
  page_number?: number | null
  error: string | null
}