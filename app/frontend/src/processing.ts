import type { Job, Page } from './types'

export type ProcessingAction = 'auto' | 'detect' | 'recognize'
export type ExportFormat = 'txt' | 'layout' | 'json'

export function needsModels(pages: Page[]) {
  return pages.some(page => !page.has_pdf_text)
}

const stages: Record<string, string> = {
  queued: 'Oczekiwanie na przetwarzanie',
  preparing: 'Przygotowanie strony',
  reading_pdf: 'Odczyt warstwy PDF',
  detecting: 'Wykrywanie linii',
  recognizing: 'Rozpoznawanie tekstu (OCR)',
  done: 'Przetwarzanie zakończone',
}

export function jobStage(job: Job) {
  const stage = stages[job.stage] ?? 'Przetwarzanie'
  return job.page_number && job.status !== 'done' ? `Strona ${job.page_number} · ${stage}` : stage
}
