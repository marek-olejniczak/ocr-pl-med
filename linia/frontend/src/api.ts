// All calls to the backend. Every function returns the parsed JSON
// or throws an ApiError with the backend's Polish message.

import type {
  CorrectorStatus, CropItem, DocumentSummary, Job, JobRequest, LineEdit, LiniaDocument, Model, Page, Stage,
} from './types'

export class ApiError extends Error {
  status: number
  // For a 409 that needs the user's consent: the request field to set to true.
  confirm: string | null

  constructor(status: number, message: string, confirm: string | null) {
    super(message)
    this.status = status
    this.confirm = confirm
  }
}

async function request<T>(method: string, url: string, body?: unknown): Promise<T> {
  const options: RequestInit = { method: method }
  if (body instanceof FormData) {
    options.body = body // the browser sets the multipart header itself
  } else if (body !== undefined) {
    options.headers = { 'Content-Type': 'application/json' }
    options.body = JSON.stringify(body)
  }

  let response: Response
  try {
    response = await fetch(url, options)
  } catch {
    throw new ApiError(0, 'Brak połączenia z serwerem aplikacji.', null)
  }

  if (!response.ok) {
    throw await errorFrom(response)
  }
  if (response.status === 204) {
    return undefined as T
  }
  return (await response.json()) as T
}

async function errorFrom(response: Response): Promise<ApiError> {
  let message = `Błąd serwera (${response.status}).`
  let confirm: string | null = null
  try {
    const body = await response.json()
    if (typeof body.detail === 'string') {
      message = body.detail
    }
    if (typeof body.confirm === 'string') {
      confirm = body.confirm
    }
  } catch {
    // not JSON: keep the general message
  }
  return new ApiError(response.status, message, confirm)
}

function documentUrl(documentId: string): string {
  return `/api/documents/${documentId}`
}

function pageUrl(documentId: string, pageId: string): string {
  return `${documentUrl(documentId)}/pages/${pageId}`
}

// --- documents ---------------------------------------------------------------

export function listDocuments(): Promise<DocumentSummary[]> {
  return request('GET', '/api/documents')
}

export function getDocument(documentId: string): Promise<LiniaDocument> {
  return request('GET', documentUrl(documentId))
}

export function uploadDocument(file: File): Promise<LiniaDocument> {
  const form = new FormData()
  form.append('file', file)
  return request('POST', '/api/documents', form)
}

export function deleteDocument(documentId: string): Promise<void> {
  return request('DELETE', documentUrl(documentId))
}

// --- editing -----------------------------------------------------------------

export function saveLines(documentId: string, pageId: string, revision: number,
                          lines: LineEdit[]): Promise<Page> {
  return request('PUT', `${pageUrl(documentId, pageId)}/lines`, { revision: revision, lines: lines })
}

export function restorePage(documentId: string, pageId: string, revision: number,
                            targetRevision: number): Promise<Page> {
  return request('POST', `${pageUrl(documentId, pageId)}/restore`,
    { revision: revision, target_revision: targetRevision })
}

// --- models and jobs ---------------------------------------------------------

export function listModels(): Promise<Model[]> {
  return request('GET', '/api/models')
}

export function getCorrectorStatus(): Promise<CorrectorStatus> {
  return request('GET', '/api/corrector')
}

export function loadModel(modelId: string): Promise<Model> {
  return request('POST', `/api/models/${modelId}/load`)
}

export function startJob(documentId: string, jobRequest: JobRequest): Promise<Job> {
  return request('POST', `${documentUrl(documentId)}/jobs`, jobRequest)
}

export function listJobs(documentId: string): Promise<Job[]> {
  return request('GET', `${documentUrl(documentId)}/jobs`)
}

// --- images and downloads (used directly as <img src> or <a href>) -----------

export function pageImageUrl(documentId: string, pageId: string): string {
  return `${pageUrl(documentId, pageId)}/image`
}

// `revision` makes the URL change when the page changes (see lineCropUrl).
export function stageImageUrl(documentId: string, pageId: string, stage: Stage,
                              detectorId: string | null, photometric: boolean, revision: number): string {
  const params = new URLSearchParams()
  params.set('v', String(revision))
  if (stage === 'detector_input' && detectorId !== null) {
    params.set('detector_id', detectorId)
    params.set('photometric', String(photometric))
  }
  return `${pageUrl(documentId, pageId)}/stages/${stage}?${params.toString()}`
}

export function getCropList(documentId: string, pageId: string): Promise<CropItem[]> {
  return request('GET', `${pageUrl(documentId, pageId)}/stages/crops`)
}

// `revision` only makes the URL change when the page changes, so the browser
// does not show an old cached crop.
export function lineCropUrl(documentId: string, pageId: string, lineId: string,
                            revision: number): string {
  return `${pageUrl(documentId, pageId)}/lines/${lineId}/crop?v=${revision}`
}

export function exportUrl(documentId: string, format: 'txt' | 'layout' | 'json'): string {
  return `${documentUrl(documentId)}/export?format=${format}`
}

// Stage images are fetched by hand (not <img>), so an unavailable stage can
// show the backend's reason instead of a broken image.
export async function fetchImage(url: string): Promise<string> {
  let response: Response
  try {
    response = await fetch(url)
  } catch {
    throw new ApiError(0, 'Brak połączenia z serwerem aplikacji.', null)
  }
  if (!response.ok) {
    throw await errorFrom(response)
  }
  const blob = await response.blob()
  return URL.createObjectURL(blob)
}
