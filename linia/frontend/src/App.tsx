// The whole window. App keeps the state that several parts share (open
// document, selected page, view, hovered line, chosen models) and passes it down.

import { useEffect, useState } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { ApiError, deleteDocument, loadModel, startJob, uploadDocument } from './api'
import { plural } from './polish'
import { startWithConfirmations } from './processing'
import { useCorrector, useDocument, useDocuments, useModels } from './queries'
import { isActive, useLatestJob } from './useLatestJob'
import { usePageSaving } from './usePageSaving'
import { useDialog } from './components/Dialog'
import { useToast } from './components/Toast'
import ModelPicker from './components/ModelPicker'
import ProcessButton from './components/ProcessButton'
import ScanView, { isTyping } from './components/ScanView'
import Sidebar from './components/Sidebar'
import TextColumn from './components/TextColumn'
import TopBar, { type View } from './components/TopBar'
import type { DocumentSummary, Job, JobAction, JobRequest, Model, Page } from './types'

export default function App() {
  const queryClient = useQueryClient()
  const { ask, dialog } = useDialog()
  const { showToast, toast } = useToast()

  const [documentId, setDocumentId] = useState<string | null>(null)
  const [pageId, setPageId] = useState<string | null>(null)
  const [view, setView] = useState<View>('split')
  const [dark, setDark] = useState<boolean>(initialDarkMode)
  const [uploading, setUploading] = useState(false)
  const [hoveredLineId, setHoveredLineId] = useState<string | null>(null)
  const [detectorId, setDetectorId] = useState<string | null>(localStorage.getItem('linia.detector'))
  const [ocrId, setOcrId] = useState<string | null>(localStorage.getItem('linia.ocr'))
  const [loadingModelIds, setLoadingModelIds] = useState<string[]>([])
  // Correction after OCR: on unless the user switched it off (remembered in the browser).
  const [postprocess, setPostprocess] = useState<boolean>(localStorage.getItem('linia.postprocess') !== '0')
  // The team's image preprocessing for the detector: on unless the user switched it off.
  const [photometric, setPhotometric] = useState<boolean>(localStorage.getItem('linia.photometric') !== '0')

  const documents = useDocuments()
  const document = useDocument(documentId).data
  const models = useModels(loadingModelIds.length > 0)
  const corrector = useCorrector().data
  const saving = usePageSaving(documentId, showToast)
  const latestJob = useLatestJob(documentId, onJobFinished)
  const job = latestJob.job

  let modelList: Model[] = []
  if (models.data !== undefined) {
    modelList = models.data
  }

  // The selected page; the first page when nothing (or a missing page) is selected.
  let page: Page | undefined = undefined
  if (document !== undefined) {
    for (const candidate of document.pages) {
      if (candidate.id === pageId) {
        page = candidate
      }
    }
    if (page === undefined) {
      page = document.pages[0]
    }
  }

  // Remember the chosen models; until the user chooses, take the first of each kind.
  useEffect(() => {
    if (detectorId === null) {
      setDetectorId(firstModelId(modelList, 'detector'))
    }
    if (ocrId === null) {
      setOcrId(firstModelId(modelList, 'ocr'))
    }
  }, [modelList, detectorId, ocrId])

  useEffect(() => {
    if (detectorId !== null) {
      localStorage.setItem('linia.detector', detectorId)
    }
    if (ocrId !== null) {
      localStorage.setItem('linia.ocr', ocrId)
    }
  }, [detectorId, ocrId])

  useEffect(() => {
    localStorage.setItem('linia.postprocess', postprocess ? '1' : '0')
  }, [postprocess])

  useEffect(() => {
    localStorage.setItem('linia.photometric', photometric ? '1' : '0')
  }, [photometric])

  useEffect(() => {
    const root = window.document.documentElement
    if (dark) {
      root.classList.add('dark')
    } else {
      root.classList.remove('dark')
    }
    localStorage.setItem('linia.dark', dark ? '1' : '0')
  }, [dark])

  // ⌘Z undo, ⇧⌘Z redo (Ctrl on Windows/Linux), for the selected page.
  useEffect(() => {
    if (page === undefined) {
      return
    }
    const pageIdNow = page.id
    function onKey(event: KeyboardEvent) {
      const commandKey = event.metaKey || event.ctrlKey
      if (!commandKey || event.key.toLowerCase() !== 'z' || isTyping(event)) {
        return
      }
      event.preventDefault()
      if (event.shiftKey) {
        saving.redo(pageIdNow)
      } else {
        saving.undo(pageIdNow)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [page, saving])

  // --- documents -------------------------------------------------------------

  function openDocument(id: string) {
    setDocumentId(id)
    setPageId(null)
  }

  async function upload(file: File) {
    setUploading(true)
    try {
      const created = await uploadDocument(file)
      await queryClient.invalidateQueries({ queryKey: ['documents'] })
      queryClient.setQueryData(['document', created.id], created)
      openDocument(created.id)
    } catch (error) {
      showToast(errorText(error), 'error')
    } finally {
      setUploading(false)
    }
  }

  async function remove(summary: DocumentSummary) {
    const answer = await ask({
      title: 'Usunąć dokument?',
      message: `„${summary.name}” zostanie usunięty razem z rozpoznanym tekstem. Tego nie da się cofnąć.`,
      confirmLabel: 'Usuń',
      danger: true,
    })
    if (answer !== 'confirm') {
      return
    }
    try {
      if (summary.id === documentId) {
        setDocumentId(null) // close it first, so nothing asks for its pages any more
        setPageId(null)
      }
      await deleteDocument(summary.id)
      queryClient.removeQueries({ queryKey: ['document', summary.id] })
      queryClient.removeQueries({ queryKey: ['jobs', summary.id] })
      await queryClient.invalidateQueries({ queryKey: ['documents'] })
    } catch (error) {
      showToast(errorText(error), 'error')
    }
  }

  // --- models and processing -------------------------------------------------

  async function load(modelId: string) {
    setLoadingModelIds([...loadingModelIds, modelId])
    try {
      await loadModel(modelId)
    } catch (error) {
      showToast(errorText(error), 'error')
    } finally {
      setLoadingModelIds((ids) => ids.filter((id) => id !== modelId))
      await queryClient.invalidateQueries({ queryKey: ['models'] })
    }
  }

  async function runJob(action: JobAction, pageIds: string[]) {
    if (document === undefined) {
      return
    }
    const request: JobRequest = { action: action, detector_id: detectorId, ocr_id: ocrId, page_ids: pageIds }
    // only when the corrector answers; otherwise every job would end with a "not available" note
    request.postprocess = postprocess && corrector !== undefined && corrector.available
    request.photometric = photometric

    // Reading text again could overwrite the user's corrections: ask what to do with them.
    if (action === 'recognize') {
      const corrected = countCorrectedLines(document.pages, pageIds)
      if (corrected > 0) {
        const answer = await ask({
          title: 'Poprawione linie',
          message: `${corrected} ${linesWord(corrected)} poprawiono ręcznie. Czy ponowne rozpoznanie ma nadpisać te poprawki?`,
          confirmLabel: 'Nadpisz',
          otherLabel: 'Pomiń poprawione',
        })
        if (answer === 'cancel') {
          return
        }
        request.overwrite_corrected = answer === 'confirm'
      }
    }

    async function askToContinue(message: string): Promise<boolean> {
      const answer = await ask({ title: 'Potwierdź przetwarzanie', message: message, confirmLabel: 'Kontynuuj' })
      return answer === 'confirm'
    }

    try {
      const documentIdNow = document.id
      const started = await startWithConfirmations(
        (jobRequest) => startJob(documentIdNow, jobRequest), request, askToContinue)
      if (started !== null) {
        latestJob.watch(started)
      }
    } catch (error) {
      showToast(errorText(error), 'error')
    }
  }

  function onJobFinished(finished: Job) {
    queryClient.invalidateQueries({ queryKey: ['models'] }) // the job may have loaded a model
    // The job replaced lines, so the old undo steps no longer fit those pages.
    if (document !== undefined) {
      for (const documentPage of document.pages) {
        saving.forgetHistory(documentPage.id)
      }
    }
    if (finished.status === 'error') {
      showToast(finished.error || 'Przetwarzanie nie powiodło się.', 'error')
    } else if (finished.error) {
      showToast(finished.error, 'note') // done, but some pages were skipped
    } else {
      showToast('Przetwarzanie zakończone')
    }
  }

  // --- layout ------------------------------------------------------------------

  let documentList: DocumentSummary[] = []
  if (documents.data !== undefined) {
    documentList = documents.data
  }
  const busy = job !== null && isActive(job)

  return (
    <div className="layout">
      <Sidebar documents={documentList} document={document} selectedPageId={page ? page.id : null}
               job={job} uploading={uploading} onOpen={openDocument} onUpload={upload}
               onDelete={remove} onSelectPage={setPageId} />

      <TopBar document={document} job={job} view={view} dark={dark}
              onView={setView} onToggleDark={() => setDark(!dark)}>
        <ModelPicker kind="detector" models={modelList} selectedId={detectorId}
                     loadingIds={loadingModelIds} onSelect={setDetectorId} onLoad={load}
                     photometric={photometric} onTogglePhotometric={() => setPhotometric(!photometric)} />
        <ModelPicker kind="ocr" models={modelList} selectedId={ocrId}
                     loadingIds={loadingModelIds} onSelect={setOcrId} onLoad={load}
                     corrector={corrector} postprocess={postprocess}
                     onTogglePostprocess={() => setPostprocess(!postprocess)} />
        {page !== undefined && (
          <>
            <div className="vsep" />
            <ProcessButton page={page} busy={busy} onRun={runJob} />
          </>
        )}
      </TopBar>

      <main className={'main view-' + view}>
        {document === undefined && (
          <div className="empty-state">
            {documents.isError && <span>Brak połączenia z serwerem aplikacji.</span>}
            {!documents.isError && <span>Wybierz dokument z listy albo dodaj nowy skan lub PDF (+).</span>}
          </div>
        )}
        {document !== undefined && page !== undefined && view !== 'text' && (
          <ScanView document={document} page={page} detectorId={detectorId} photometric={photometric}
                    hoveredLineId={hoveredLineId}
                    canUndo={saving.canUndo(page.id)} canRedo={saving.canRedo(page.id)}
                    onHoverLine={setHoveredLineId} onChangeLines={saving.save}
                    onUndo={() => saving.undo(page!.id)} onRedo={() => saving.redo(page!.id)} />
        )}
        {document !== undefined && page !== undefined && view !== 'scan' && (
          <TextColumn document={document} selectedPage={page} job={job}
                      hoveredLineId={hoveredLineId} onHoverLine={setHoveredLineId}
                      onSelectPage={setPageId} onSaveLines={saving.save}
                      onMessage={(text) => showToast(text)} />
        )}
      </main>
      {dialog}
      {toast}
    </div>
  )
}

function initialDarkMode(): boolean {
  const saved = localStorage.getItem('linia.dark')
  if (saved !== null) {
    return saved === '1'
  }
  return window.matchMedia('(prefers-color-scheme: dark)').matches
}

function firstModelId(models: Model[], kind: 'detector' | 'ocr'): string | null {
  for (const model of models) {
    if (model.kind === kind) {
      return model.id
    }
  }
  return null
}

// Corrected lines on the pages a job will touch (no page ids = all pages).
function countCorrectedLines(pages: Page[], pageIds: string[]): number {
  let count = 0
  for (const page of pages) {
    if (pageIds.length > 0 && !pageIds.includes(page.id)) {
      continue
    }
    for (const line of page.lines) {
      if (line.corrected) {
        count += 1
      }
    }
  }
  return count
}

function linesWord(count: number): string {
  return plural(count, 'linię', 'linie', 'linii')
}

export function errorText(error: unknown): string {
  if (error instanceof ApiError) {
    return error.message
  }
  return 'Coś poszło nie tak. Spróbuj ponownie.'
}
