// The whole window. App keeps the state that several parts share
// (open document, selected page, view, hovered line) and passes it down.

import { useEffect, useState } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { deleteDocument, uploadDocument, ApiError } from './api'
import { useDocument, useDocuments } from './queries'
import { useDialog } from './components/Dialog'
import { useToast } from './components/Toast'
import Sidebar from './components/Sidebar'
import TextColumn from './components/TextColumn'
import ScanView, { isTyping } from './components/ScanView'
import { usePageSaving } from './usePageSaving'
import TopBar, { type View } from './components/TopBar'
import type { DocumentSummary, Page } from './types'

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

  const documents = useDocuments()
  const documentQuery = useDocument(documentId)
  const document = documentQuery.data
  const saving = usePageSaving(documentId, showToast)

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
      await deleteDocument(summary.id)
      if (summary.id === documentId) {
        setDocumentId(null)
        setPageId(null)
      }
      queryClient.removeQueries({ queryKey: ['document', summary.id] })
      await queryClient.invalidateQueries({ queryKey: ['documents'] })
    } catch (error) {
      showToast(errorText(error), 'error')
    }
  }

  let documentList: DocumentSummary[] = []
  if (documents.data !== undefined) {
    documentList = documents.data
  }

  return (
    <div className="layout">
      <Sidebar documents={documentList} document={document} selectedPageId={page ? page.id : null}
               job={null} uploading={uploading} onOpen={openDocument} onUpload={upload}
               onDelete={remove} onSelectPage={setPageId} />
      <TopBar document={document} job={null} view={view} dark={dark}
              onView={setView} onToggleDark={() => setDark(!dark)} />
      <main className={'main view-' + view}>
        {document === undefined && (
          <div className="empty-state">
            {documents.isError && <span>Brak połączenia z serwerem aplikacji.</span>}
            {!documents.isError && <span>Wybierz dokument z listy albo dodaj nowy skan lub PDF (+).</span>}
          </div>
        )}
        {document !== undefined && page !== undefined && view !== 'text' && (
          <ScanView document={document} page={page} hoveredLineId={hoveredLineId}
                    canUndo={saving.canUndo(page.id)} canRedo={saving.canRedo(page.id)}
                    onHoverLine={setHoveredLineId} onChangeLines={saving.save}
                    onUndo={() => saving.undo(page!.id)} onRedo={() => saving.redo(page!.id)} />
        )}
        {document !== undefined && page !== undefined && view !== 'scan' && (
          <TextColumn document={document} selectedPage={page} job={null}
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

export function errorText(error: unknown): string {
  if (error instanceof ApiError) {
    return error.message
  }
  return 'Coś poszło nie tak. Spróbuj ponownie.'
}
