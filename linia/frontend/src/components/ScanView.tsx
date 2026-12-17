// The scan column: the page with its boxes, zoom, box editing, undo/redo,
// and the switch to the processing stages preview.

import { useEffect, useRef, useState } from 'react'
import { Layers, Minus, PenLine, Plus, Redo2, SquareDashed, Undo2 } from 'lucide-react'
import { pageImageUrl } from '../api'
import { removeLine } from '../lines'
import type { Line, LiniaDocument, Page } from '../types'
import PageCanvas from './PageCanvas'
import StagesPanel from './StagesPanel'

const MIN_ZOOM = 0.5
const MAX_ZOOM = 3
const ZOOM_STEP = 0.25
const SIDE_MARGIN = 40 // pixels left free around the page at 100 %

type Props = {
  document: LiniaDocument
  page: Page
  detectorId: string | null
  photometric: boolean
  hoveredLineId: string | null
  canUndo: boolean
  canRedo: boolean
  onHoverLine: (lineId: string | null) => void
  onChangeLines: (pageId: string, lines: Line[]) => void
  onUndo: () => void
  onRedo: () => void
}

export default function ScanView(props: Props) {
  const { page } = props
  const [zoom, setZoom] = useState(1)
  const [showBoxes, setShowBoxes] = useState(true)
  const [editMode, setEditMode] = useState(false)
  const [selectedLineId, setSelectedLineId] = useState<string | null>(null)
  const [showStages, setShowStages] = useState(false)
  const viewport = useViewport()

  // Another page: nothing is selected there.
  useEffect(() => {
    setSelectedLineId(null)
  }, [page.id])

  // Delete or Backspace removes the selected box (not while typing text).
  useEffect(() => {
    if (!editMode || selectedLineId === null) {
      return
    }
    function onKey(event: KeyboardEvent) {
      if (isTyping(event)) {
        return
      }
      if (event.key === 'Delete' || event.key === 'Backspace') {
        event.preventDefault()
        props.onChangeLines(page.id, removeLine(page.lines, selectedLineId as string))
        setSelectedLineId(null)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [editMode, selectedLineId, page, props])

  function changeZoom(step: number) {
    let next = zoom + step
    next = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, next))
    setZoom(next)
  }

  function toggleEditMode() {
    setEditMode(!editMode)
    setSelectedLineId(null)
  }

  let scale = 0
  if (viewport.width > SIDE_MARGIN && viewport.height > SIDE_MARGIN) {
    scale = Math.min((viewport.width - SIDE_MARGIN) / page.width,
                     (viewport.height - SIDE_MARGIN) / page.height) * zoom
  }

  return (
    <section className="scan-column">
      {showStages && <StagesPanel document={props.document} page={page} detectorId={props.detectorId}
                                   photometric={props.photometric} />}
      <div className="scan-scroller" ref={viewport.ref} hidden={showStages}>
        {scale > 0 && (
          <PageCanvas imageUrl={pageImageUrl(props.document.id, page.id)} page={page} scale={scale}
                      showBoxes={showBoxes} editMode={editMode}
                      hoveredLineId={props.hoveredLineId} selectedLineId={selectedLineId}
                      onHoverLine={props.onHoverLine} onSelectLine={setSelectedLineId}
                      onChangeLines={(lines) => props.onChangeLines(page.id, lines)} />
        )}
      </div>

      {editMode && !showStages && (
        <div className="edit-hint glass">
          Przeciągnij po pustym miejscu, żeby dodać ramkę · <kbd>Delete</kbd> usuwa zaznaczoną
        </div>
      )}

      <div className="scan-toolbar glass">
        <button className="icon-button" title="Pomniejsz" onClick={() => changeZoom(-ZOOM_STEP)}
                disabled={zoom <= MIN_ZOOM}><Minus size={16} /></button>
        <button className="icon-button zoom-value" title="Dopasuj całą stronę"
          onClick={() => setZoom(1)}>{Math.round(zoom * 100)}%</button>
        <button className="icon-button" title="Powiększ" onClick={() => changeZoom(ZOOM_STEP)}
                disabled={zoom >= MAX_ZOOM}><Plus size={16} /></button>
        <div className="vsep" />
        <button className={showBoxes ? 'icon-button on' : 'icon-button'} title="Pokaż wszystkie ramki"
                onClick={() => setShowBoxes(!showBoxes)}><SquareDashed size={16} />Ramki</button>
        <button className={editMode ? 'icon-button on' : 'icon-button'} title="Edytuj ramki"
                onClick={toggleEditMode}><PenLine size={16} />Edytuj</button>
        <div className="vsep" />
        <button className="icon-button" title="Cofnij (⌘Z)" disabled={!props.canUndo}
                onClick={props.onUndo}><Undo2 size={16} /></button>
        <button className="icon-button" title="Ponów (⇧⌘Z)" disabled={!props.canRedo}
                onClick={props.onRedo}><Redo2 size={16} /></button>
        <div className="vsep" />
        <button className={showStages ? 'icon-button on' : 'icon-button'} title="Podgląd etapów przetwarzania"
                onClick={() => setShowStages(!showStages)}><Layers size={16} />Etapy</button>
      </div>
    </section>
  )
}

// The width of an element, kept up to date when the window or the layout changes.
function useViewport() {
  const ref = useRef<HTMLDivElement>(null)
  const [size, setSize] = useState({ width: 0, height: 0 })

  useEffect(() => {
    const element = ref.current
    if (element === null) {
      return
    }
    const observer = new ResizeObserver(() => setSize({ width: element.clientWidth, height: element.clientHeight }))
    observer.observe(element)
    return () => observer.disconnect()
  }, [])

  return { ref, ...size }
}

export function isTyping(event: KeyboardEvent): boolean {
  const target = event.target as HTMLElement | null
  if (target === null) {
    return false
  }
  return target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.isContentEditable
}
