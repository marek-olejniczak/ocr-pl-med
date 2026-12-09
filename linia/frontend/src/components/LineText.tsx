// One line of the document text. Click it to edit: a text box appears, with
// the matching piece of the scan above it, so the text can be compared.

import { useState } from 'react'
import { lineCropUrl } from '../api'
import type { Line, Page } from '../types'

type Props = {
  documentId: string
  page: Page
  line: Line
  highlighted: boolean
  editing: boolean
  onHover: (lineId: string | null) => void
  onStartEditing: () => void
  onStopEditing: () => void
  onSave: (text: string) => void
}

export default function LineText(props: Props) {
  const { line } = props

  if (props.editing) {
    return <LineEditor {...props} />
  }

  let className = 'text-line'
  let title: string | undefined = undefined
  if (props.highlighted) {
    className += ' highlighted'
  }
  if (line.stale) {
    className += ' stale'
    title = 'Ramka przesunięta po odczytaniu – tekst może nie pasować'
  } else if (line.corrected) {
    className += ' corrected'
    title = 'Poprawione ręcznie'
  } else if (correctorChanged(line)) {
    title = `Poprawione przez korektę po OCR (OCR odczytał: „${line.ocr_text}”)`
  }

  return (
    <span className={className} title={title} data-line-id={line.id}
          onMouseEnter={() => props.onHover(line.id)} onMouseLeave={() => props.onHover(null)}
          onClick={props.onStartEditing}>
      {line.text === '' && <span className="empty">(pusta linia)</span>}
      {line.text}
    </span>
  )
}

function LineEditor(props: Props) {
  const [text, setText] = useState(props.line.text)

  function finish() {
    if (text !== props.line.text) {
      props.onSave(text)
    }
    props.onStopEditing()
  }

  function onKeyDown(event: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      finish()
    }
    if (event.key === 'Escape') {
      props.onStopEditing() // drop the change
    }
  }

  let rows = 1
  if (text.includes('\n')) {
    rows = text.split('\n').length
  }

  return (
    <div className="line-editor">
      <img src={lineCropUrl(props.documentId, props.page.id, props.line.id, props.page.revision)}
           alt="Fragment skanu tej linii" />
      {correctorChanged(props.line) && (
        <div className="hint">
          Przed korektą po OCR: „{props.line.ocr_text}”{' '}
          <button className="link-button" onMouseDown={(event) => event.preventDefault()}
                  onClick={() => setText(props.line.ocr_text as string)}>przywróć</button>
        </div>
      )}
      <textarea autoFocus rows={rows} value={text} aria-label="Tekst linii"
                onChange={(event) => setText(event.target.value)}
                onKeyDown={onKeyDown} onBlur={finish} />
      <div className="hint"><kbd>⏎</kbd> zapisz · <kbd>⇧⏎</kbd> nowa linia · <kbd>Esc</kbd> anuluj</div>
    </div>
  )
}

// The corrector changed this line's text (OCR's own text is kept in ocr_text).
function correctorChanged(line: Line): boolean {
  return line.ocr_text !== null && line.ocr_text !== line.original_text
}
