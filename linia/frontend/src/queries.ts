// Server data, read through TanStack Query. It caches the answers, so every
// component can ask for the same document without sending a new request.

import { useQuery } from '@tanstack/react-query'
import { getCorrectorStatus, getDocument, listDocuments, listModels } from './api'

export function useDocuments() {
  return useQuery({ queryKey: ['documents'], queryFn: listDocuments })
}

export function useDocument(documentId: string | null) {
  return useQuery({
    queryKey: ['document', documentId],
    queryFn: () => getDocument(documentId as string),
    enabled: documentId !== null,
  })
}

// Model status changes outside the app (containers start and stop),
// so it is checked again every few seconds; faster while a model is loading.
export function useModels(fast: boolean) {
  let interval = 15000
  if (fast) {
    interval = 2000
  }
  return useQuery({ queryKey: ['models'], queryFn: listModels, refetchInterval: interval })
}

// Is the post-OCR corrector service running? Checked now and then, like the models.
export function useCorrector() {
  return useQuery({ queryKey: ['corrector'], queryFn: getCorrectorStatus, refetchInterval: 15000 })
}
