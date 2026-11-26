import { useState } from 'react'
import { Check, ScanText, Save, Trash2 } from 'lucide-react'
import type { Line, Page } from './types'

function TextEditor({ line, busy, onSave }: { line: Line; busy: boolean; onSave: (text: string) => Promise<unknown> }) {
  const [draft, setDraft] = useState(line.text)
  return <div className="text-editor">
    <div className="section-label">Transkrypcja</div>
    <textarea aria-label="Tekst wybranej linii" value={draft} disabled={busy}
      onChange={event => setDraft(event.target.value)} rows={5}
      onBlur={() => { if (draft !== line.text) void onSave(draft) }} />
    <div className="editor-meta">
      <span>{line.corrected ? 'Po korekcie' : line.text ? 'Wynik modelu' : 'Brak tekstu'}</span>
      <button className="small-button" title="Zapisz tekst" aria-label="Zapisz tekst"
        disabled={busy} onClick={() => { if (draft !== line.text) void onSave(draft) }}><Save size={14} /> Zapisz</button>
    </div>
  </div>
}

export function LinePanel({ page, selected, busy, onSelect, onText, onRecognize, onDelete }: {
  page: Page; selected?: Line; busy: boolean
  onSelect: (id: string) => void; onText: (text: string) => Promise<unknown>
  onRecognize: () => void; onDelete: () => void
}) {
  const index = page.lines.findIndex(line => line.id === selected?.id)
  return <aside className="line-panel">
    <div className="panel-heading"><h2>Linie tekstu</h2><span className="count">{String(page.lines.length).padStart(2, '0')}</span></div>
    <div className="line-list">
      {!page.lines.length && <div className="list-empty"><ScanText size={28} strokeWidth={1.2} /><p>Brak wykrytych linii</p></div>}
      {page.lines.map((line, position) => <button key={line.id} className={`line-row ${selected?.id === line.id ? 'selected' : ''}`}
        disabled={busy} aria-label={`Linia ${position + 1}: ${line.text || 'brak tekstu'}`} onClick={() => onSelect(line.id)}>
        <span className="line-number">{String(position + 1).padStart(2, '0')}</span>
        <span className={`line-text ${!line.text ? 'muted' : ''}`}>{line.text || 'Brak tekstu'}</span>
        {line.stale ? <span className="stale-dot" title="Ramka zmieniona; OCR nieaktualny" /> : line.corrected ? <Check size={14} className="corrected" /> : null}
      </button>)}
    </div>
    {selected && <div className="line-details">
      <div className="detail-title"><span>Linia {String(index + 1).padStart(2, '0')}</span>
        <span className="confidence">{selected.score !== null ? `${Math.round(selected.score * 100)}% detekcji` : 'Ręczna ramka'}</span></div>
      {selected.stale && <div className="stale-message">OCR nieaktualny po zmianie ramki</div>}
      <TextEditor key={`${selected.id}-${page.revision}`} line={selected} busy={busy} onSave={onText} />
      <div className="detail-actions">
        <button className="secondary" disabled={busy} onClick={onRecognize}><ScanText size={16} /> OCR linii</button>
        <button className="icon-button danger" disabled={busy} title="Usuń linię" aria-label="Usuń linię" onClick={onDelete}><Trash2 size={16} /></button>
      </div>
    </div>}
  </aside>
}