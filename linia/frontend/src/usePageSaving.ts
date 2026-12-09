// Saving a page's lines, and undo / redo.
//
// The change is shown at once (we write it into the cached document), then
// sent to the backend. Saves run one after another, never at the same time:
// each one needs the revision the previous one produced, otherwise the
// backend would answer 409 (the page changed meanwhile).

import { useRef, useState } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { ApiError, restorePage, saveLines } from './api'
import { PageHistory } from './history'
import { toEdits } from './lines'
import type { Line, LiniaDocument, Page } from './types'

type ShowMessage = (text: string, kind: 'success' | 'note' | 'error') => void

export function usePageSaving(documentId: string | null, showMessage: ShowMessage) {
  const queryClient = useQueryClient()
  const history = useRef(new PageHistory()).current
  const queue = useRef<Promise<void>>(Promise.resolve())
  const pending = useRef(0) // saves waiting or running
  const [, setHistoryVersion] = useState(0) // re-render when undo/redo availability changes

  function cachedPage(pageId: string): Page | undefined {
    const document = queryClient.getQueryData<LiniaDocument>(['document', documentId])
    if (document === undefined) {
      return undefined
    }
    for (const page of document.pages) {
      if (page.id === pageId) {
        return page
      }
    }
    return undefined
  }

  function putPage(newPage: Page) {
    queryClient.setQueryData<LiniaDocument>(['document', documentId], (document) => {
      if (document === undefined) {
        return document
      }
      const pages: Page[] = []
      for (const page of document.pages) {
        if (page.id === newPage.id) {
          pages.push(newPage)
        } else {
          pages.push(page)
        }
      }
      return { ...document, pages: pages }
    })
  }

  // The backend's answer becomes the page. If more saves are still waiting,
  // keep the lines on screen (they already contain the next change) and only
  // take the new revision number.
  function acceptSavedPage(saved: Page) {
    pending.current -= 1
    if (pending.current === 0) {
      putPage(saved)
      return
    }
    const current = cachedPage(saved.id)
    if (current !== undefined) {
      putPage({ ...current, revision: saved.revision })
    }
  }

  function fail(pageId: string, error: unknown) {
    pending.current -= 1
    history.forget(pageId)
    setHistoryVersion((version) => version + 1)
    queryClient.invalidateQueries({ queryKey: ['document', documentId] }) // load the real state again
    if (error instanceof ApiError) {
      showMessage(error.message, 'error')
    } else {
      showMessage('Nie udało się zapisać zmian.', 'error')
    }
  }

  function enqueue(work: () => Promise<void>) {
    pending.current += 1
    queue.current = queue.current.then(work)
  }

  function save(pageId: string, lines: Line[]) {
    if (documentId === null) {
      return
    }
    const page = cachedPage(pageId)
    if (page === undefined) {
      return
    }
    putPage({ ...page, lines: lines }) // show the change at once
    const id = documentId

    enqueue(async () => {
      const current = cachedPage(pageId)
      if (current === undefined) {
        pending.current -= 1
        return
      }
      try {
        const saved = await saveLines(id, pageId, current.revision, toEdits(lines))
        history.recordEdit(pageId, current.revision)
        setHistoryVersion((version) => version + 1)
        acceptSavedPage(saved)
      } catch (error) {
        fail(pageId, error)
      }
    })
  }

  function restore(pageId: string, direction: 'undo' | 'redo') {
    if (documentId === null) {
      return
    }
    const id = documentId

    enqueue(async () => {
      const current = cachedPage(pageId)
      let target: number | null = null
      if (direction === 'undo') {
        target = history.undoTarget(pageId)
      } else {
        target = history.redoTarget(pageId)
      }
      if (current === undefined || target === null) {
        pending.current -= 1
        return
      }
      try {
        const restored = await restorePage(id, pageId, current.revision, target)
        if (direction === 'undo') {
          history.afterUndo(pageId, current.revision)
        } else {
          history.afterRedo(pageId, current.revision)
        }
        setHistoryVersion((version) => version + 1)
        acceptSavedPage(restored)
      } catch (error) {
        fail(pageId, error)
      }
    })
  }

  return {
    save: save,
    undo: (pageId: string) => restore(pageId, 'undo'),
    redo: (pageId: string) => restore(pageId, 'redo'),
    canUndo: (pageId: string) => history.canUndo(pageId),
    canRedo: (pageId: string) => history.canRedo(pageId),
    // after a processing job the old steps no longer apply
    forgetHistory: (pageId: string) => {
      history.forget(pageId)
      setHistoryVersion((version) => version + 1)
    },
  }
}
