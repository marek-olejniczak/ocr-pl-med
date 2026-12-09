// The recognised text of the whole document, page by page.
// This is the main thing the user came for: read, compare, correct, copy.

import { useEffect, useRef, useState } from 'react'
import { Copy, Download } from 'lucide-react'
import { exportUrl } from '../api'
import { countWords, documentText, isNewLine, replaceText } from '../lines'
import { useMenu } from '../useMenu'
import type { Job, Line, LiniaDocument, Page } from '../types'
import LineText from './LineText'
import { pagesWord } from './TopBar'

type Props = {
  document: LiniaDocument
  selectedPage: Page
  job: Job | null
  hoveredLineId: string | null
  onHoverLine: (lineId: string | null) => void
  onSelectPage: (pageId: string) => void
  onSaveLines: (pageId: string, lines: Line[]) => void
  onMessage: (text: string) => void
}

export default function TextColumn(props: Props) {
  const { document } = props
  const [editingLineId, setEditingLineId] = useState<string | null>(null)
  const exportMenu = useMenu()
  const scrollArea = useRef<HTMLDivElement>(null)

  // When another page is chosen (e.g. in the sidebar) and its text is not
  // on screen, scroll to it. A click on a visible line does not move anything.
  useEffect(() => {
    const area = scrollArea.current
    if (area === null) {
      return
    }
    const header = area.querySelector(`[data-page-id="${props.selectedPage.id}"]`)
    if (header === null || header.parentElement === null) {
      return
    }
    const pageBox = header.parentElement.getBoundingClientRect()
    const areaBox = area.getBoundingClientRect()
    const visible = pageBox.bottom > areaBox.top && pageBox.top < areaBox.bottom
    if (!visible) {
      header.scrollIntoView({ block: 'start' })
    }
  }, [props.selectedPage.id])

  async function copyAll() {
    try {
      await navigator.clipboard.writeText(documentText(document))
      props.onMessage('Skopiowano tekst całego dokumentu')
    } catch {
      props.onMessage('Przeglądarka nie pozwoliła skopiować tekstu')
    }
  }

  function saveText(page: Page, lineId: string, text: string) {
    props.onSaveLines(page.id, replaceText(page.lines, lineId, text))
  }

  const pageCount = document.pages.length

  return (
    <section className="text-column">
      <div className="text-header">
        <span className="stats">
          <b>{pageCount}</b> {pagesWord(pageCount)} · <b>{countWords(document)}</b> słów
        </span>
        <span className="spacer" />
        <button className="chip" onClick={copyAll}><Copy size={14} />Kopiuj</button>
        <div className="menu-anchor" ref={exportMenu.ref}>
          <button className="chip" onClick={() => exportMenu.setOpen(!exportMenu.open)}>
            <Download size={14} />Eksport
          </button>
          {exportMenu.open && (
            <div className="menu glass" onClick={() => exportMenu.setOpen(false)}>
              <a className="menu-item" href={exportUrl(document.id, 'txt')} download>
                <span className="grow">Tekst (TXT)<small>linie w kolejności czytania</small></span>
              </a>
              <a className="menu-item" href={exportUrl(document.id, 'layout')} download>
                <span className="grow">Tekst z układem (TXT)<small>zachowuje kolumny i pola wyboru [x]</small></span>
              </a>
              <a className="menu-item" href={exportUrl(document.id, 'json')} download>
                <span className="grow">JSON<small>wszystkie dane: ramki, tekst, źródło</small></span>
              </a>
            </div>
          )}
        </div>
      </div>

      <div className="document-text" ref={scrollArea}>
        {document.pages.map((page) => (
          <PageText key={page.id} documentId={document.id} page={page} job={props.job}
                    selected={page.id === props.selectedPage.id}
                    hoveredLineId={props.hoveredLineId} editingLineId={editingLineId}
                    onHoverLine={props.onHoverLine} onSelectPage={props.onSelectPage}
                    onEditLine={setEditingLineId} onSaveText={saveText} />
        ))}
      </div>
    </section>
  )
}

type PageTextProps = {
  documentId: string
  page: Page
  job: Job | null
  selected: boolean
  hoveredLineId: string | null
  editingLineId: string | null
  onHoverLine: (lineId: string | null) => void
  onSelectPage: (pageId: string) => void
  onEditLine: (lineId: string | null) => void
  onSaveText: (page: Page, lineId: string, text: string) => void
}

function PageText(props: PageTextProps) {
  const { page } = props
  const beingProcessed = props.job !== null && props.job.status === 'running'
    && props.job.page_number === page.number

  let status = ''
  if (beingProcessed) {
    status = '· przetwarzanie…'
  }
  let headerClass = 'page-header'
  if (props.selected) {
    headerClass += ' selected'
  }

  return (
    <div>
      <div className={headerClass} data-page-id={page.id} onClick={() => props.onSelectPage(page.id)}>
        STRONA {page.number} <span className="status">{status}</span>
      </div>
      <div className="page-lines">
        {page.lines.length === 0 && beingProcessed && <Skeleton />}
        {page.lines.length === 0 && !beingProcessed && (
          <span className="no-text">Brak tekstu – przetwórz stronę albo dodaj ramki na skanie.</span>
        )}
        {page.lines.map((line) => (
          <LineText key={line.id} documentId={props.documentId} page={page} line={line}
                    highlighted={line.id === props.hoveredLineId}
                    editing={line.id === props.editingLineId && !isNewLine(line)}
                    onHover={props.onHoverLine}
                    onStartEditing={() => { props.onSelectPage(page.id); props.onEditLine(line.id) }}
                    onStopEditing={() => props.onEditLine(null)}
                    onSave={(text) => props.onSaveText(page, line.id, text)} />
        ))}
      </div>
    </div>
  )
}

function Skeleton() {
  return (
    <>
      <span className="skeleton" style={{ width: '40%', height: 18 }} />
      <span className="skeleton" style={{ width: '88%' }} />
      <span className="skeleton" style={{ width: '72%' }} />
    </>
  )
}
