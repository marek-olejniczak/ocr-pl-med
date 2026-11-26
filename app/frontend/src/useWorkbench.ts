import { useEffect, useRef, useState } from 'react'
import { api, json } from './api'
import { jobStage, needsModels, type ExportFormat, type ProcessingAction } from './processing'
import type { Bbox, Document, DocumentSummary, Job, Line, LineInput, Model, Page } from './types'

export function useWorkbench() {
  const [documents, setDocuments] = useState<DocumentSummary[]>([])
  const [document, setDocument] = useState<Document | null>(null)
  const current = useRef<Document | null>(null)
  const [pageId, setPageId] = useState('')
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [models, setModels] = useState<Model[]>([])
  const [detector, setDetector] = useState('')
  const [ocr, setOcr] = useState('')
  const [job, setJob] = useState<Job | null>(null)
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState('')
  const [saving, setSaving] = useState(false)
  const [importing, setImporting] = useState(false)
  const [refreshing, setRefreshing] = useState(false)
  const [saved, setSaved] = useState(false)
  const [exporting, setExporting] = useState(false)
  const [history, setHistory] = useState<number[]>([])
  const [future, setFuture] = useState<number[]>([])
  const saveFailure = useRef<Error | null>(null)
  const pending = useRef<Promise<unknown>>(Promise.resolve())
  const generation = useRef(0)
  const page = document?.pages.find(item => item.id === pageId) ?? document?.pages[0]
  const selected = page?.lines.find(line => line.id === selectedId)
  const busy = saving || importing || exporting || submitting || job?.status === 'queued' || job?.status === 'running'

  function remember(value: Document) {
    current.current = value
    setDocument(value)
    localStorage.setItem('linia-document', value.id)
  }

  async function refreshModels() {
    setRefreshing(true)
    try {
      const profiles = await api<Model[]>('/models')
      setModels(profiles)
      setDetector(previous => previous || profiles.find(profile => profile.kind === 'detector')?.id || '')
      setOcr(previous => previous || profiles.find(profile => profile.id === 'surya')?.id || profiles.find(profile => profile.kind === 'ocr')?.id || '')
    } catch (issue) { setError(String(issue instanceof Error ? issue.message : issue)) }
    finally { setRefreshing(false) }
  }

  async function open(id: string) {
    const request = ++generation.current
    try {
      await pending.current
      const value = await api<Document>(`/documents/${id}`)
      if (request !== generation.current) return
      remember(value)
      setPageId(value.pages[0]?.id || '')
      setSelectedId(null)
      setHistory([])
      setFuture([])
      setSaved(false)
      setJob(null)
    } catch (issue) { setError((issue as Error).message) }
  }

  useEffect(() => {
    void api<DocumentSummary[]>('/documents').then(items => {
      setDocuments(items)
      const last = localStorage.getItem('linia-document')
      const first = items.find(item => item.id === last) ?? items[0]
      if (first) void open(first.id)
    }).catch(issue => setError(issue.message))
    void refreshModels()
  }, [])

  useEffect(() => {
    if (!job || !['queued', 'running'].includes(job.status)) return
    let fetching = false
    const interval = window.setInterval(() => {
      if (fetching) return
      fetching = true
      void api<Job>(`/jobs/${job.id}`).then(async next => {
        if (next.status === 'done' || next.status === 'error') {
          if (next.error) setError(`${jobStage(next)}: ${next.error}`)
          const id = current.current?.id
          if (id) remember(await api<Document>(`/documents/${id}`))
          setHistory([])
          setFuture([])
          void refreshModels()
        }
        setJob(next)
      }).catch(issue => { setError(issue.message); setJob(null) }).finally(() => { fetching = false })
    }, 750)
    return () => window.clearInterval(interval)
  }, [job?.id, job?.status])

  async function upload(file?: File) {
    if (!file) return
    if (file.size > 25 * 1024 * 1024) { setError('Maksymalny rozmiar pliku to 25 MB.'); return }
    setImporting(true)
    setError('')
    try {
      await pending.current
      const body = new FormData()
      body.append('file', file)
      const value = await api<Document>('/documents', { method: 'POST', body })
      generation.current++
      remember(value)
      setPageId(value.pages[0].id)
      setSelectedId(null)
      setHistory([])
      setFuture([])
      setJob(null)
      setSaved(true)
      setDocuments(await api<DocumentSummary[]>('/documents'))
    } catch (issue) { setError((issue as Error).message) }
    finally { setImporting(false) }
  }

  function updateLines(change: (lines: Line[]) => LineInput[], recordHistory = true) {
    const id = current.current?.id
    const targetPage = page?.id
    if (!id || !targetPage) return Promise.resolve<Page | undefined>(undefined)
    setSaving(true)
    setSaved(false)
    const operation = pending.current.then(async () => {
      saveFailure.current = null
      const previous = current.current?.pages.find(item => item.id === targetPage)
      if (!previous || current.current?.id !== id) return undefined
      const lines = change(previous.lines)
      const next = await api<Page>(`/documents/${id}/pages/${targetPage}/lines`, json('PUT', { revision: previous.revision, lines }))
      if (recordHistory) { setHistory(items => [...items.slice(-29), previous.revision]); setFuture([]) }
      remember({ ...current.current, pages: current.current.pages.map(item => item.id === targetPage ? next : item) })
      setSaved(true)
      return next
    })
    pending.current = operation.catch(issue => { saveFailure.current = issue })
    return operation.catch(issue => { setError(issue.message); return undefined }).finally(() => setSaving(false))
  }

  async function addLine(bbox: Bbox) {
    const previousIds = new Set(page?.lines.map(line => line.id))
    const next = await updateLines(lines => [...lines, { bbox, text: '' }])
    setSelectedId(next?.lines.find(line => !previousIds.has(line.id))?.id ?? null)
  }

  async function undo(redo = false) {
    const source = redo ? future : history
    const snapshot = source.at(-1)
    if (snapshot === undefined || !page || !document) return
    const previous = page.revision
    setSaving(true)
    try {
      await pending.current
      const restored = await api<Page>(`/documents/${document.id}/pages/${page.id}/restore`, json('POST', {
        revision: previous, target_revision: snapshot,
      }))
      remember({ ...document, pages: document.pages.map(item => item.id === page.id ? restored : item) })
      if (redo) { setFuture(items => items.slice(0, -1)); setHistory(items => [...items, previous]) }
      else { setHistory(items => items.slice(0, -1)); setFuture(items => [...items, previous]) }
      setSelectedId(null)
      setSaved(true)
    } catch (issue) { setError((issue as Error).message) }
    finally { setSaving(false) }
  }

  async function exportDocument(format: ExportFormat) {
    if (!current.current) return
    setExporting(true)
    try {
      await pending.current
      if (saveFailure.current) throw saveFailure.current
      const response = await fetch(`/api/documents/${current.current.id}/export?format=${format}`)
      if (!response.ok) throw new Error('Eksport nie powiódł się.')
      const url = URL.createObjectURL(await response.blob())
      const link = window.document.createElement('a')
      link.href = url
      link.download = format === 'layout' ? 'ocr-result-layout.txt' : `ocr-result.${format}`
      link.click()
      window.setTimeout(() => URL.revokeObjectURL(url), 1000)
    } catch (issue) { setError((issue as Error).message) }
    finally { setExporting(false) }
  }

  async function run(action: ProcessingAction, { wholeDocument = false, selectedOnly = false } = {}) {
    if (!document || !page || busy) return
    setError('')
    setSubmitting(true)
    try {
      await pending.current
      if (saveFailure.current) throw saveFailure.current
      const latest = current.current
      if (!latest || latest.id !== document.id) return
      const pages = wholeDocument ? latest.pages : latest.pages.filter(item => item.id === page.id)
      const useModels = action !== 'auto' || needsModels(pages)
      const remote = useModels ? models.filter(model => model.remote &&
        ((action !== 'recognize' && model.id === detector) || (action !== 'detect' && model.id === ocr))) : []
      const existing = action !== 'recognize' && pages.some(item => item.lines.length > 0)
      const scope = wholeDocument ? 'w całym dokumencie' : 'na tej stronie'
      if (existing && !window.confirm(`Przetwarzanie zastąpi ramki i tekst ${scope}. Kontynuować?`)) return
      if (selectedOnly && selected?.corrected && !window.confirm('Ponowne OCR zastąpi ręcznie poprawiony tekst tej linii. Kontynuować?')) return
      if (remote.length && !window.confirm(`Obrazy zostaną wysłane do: ${remote.map(model => model.url).join(', ')}. Kontynuować?`)) return
      const next = await api<Job>(`/documents/${document.id}/jobs`, json('POST', {
        action, detector_id: detector, ocr_id: ocr, page_ids: wholeDocument ? [] : [page.id],
        line_ids: selectedOnly && selectedId ? [selectedId] : [],
        overwrite_corrected: selectedOnly, replace_existing: existing,
      }))
      setJob(next)
    } catch (issue) { setError((issue as Error).message) }
    finally { setSubmitting(false) }
  }

  async function removeDocument() {
    if (!document || !window.confirm(`Usunąć dokument „${document.name}” i jego wyniki z komputera?`)) return
    try {
      await pending.current
      await api(`/documents/${document.id}`, { method: 'DELETE' })
      generation.current++
      current.current = null
      setDocument(null)
      setSelectedId(null)
      setHistory([])
      setFuture([])
      localStorage.removeItem('linia-document')
      setDocuments(await api<DocumentSummary[]>('/documents'))
    } catch (issue) { setError((issue as Error).message) }
  }

  function selectPage(id: string) {
    setPageId(id)
    setSelectedId(null)
    setHistory([])
    setFuture([])
  }

  return { documents, document, page, selected, selectedId, setSelectedId, models, detector, setDetector,
    ocr, setOcr, job, error, setError, saving, saved, importing, exporting, refreshing, busy, history, future,
    open, upload, updateLines, addLine, undo, run, removeDocument, selectPage, refreshModels, exportDocument }
}