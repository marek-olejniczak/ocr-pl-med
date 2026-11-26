import { useRef, useState } from 'react'
import { Check, ChevronLeft, ChevronRight, Download, FilePlus2, FileText, Focus, Layers2, Loader2,
  Maximize, MousePointer2, Plus, Redo2, RefreshCw, ScanLine, ScanText, SquareDashed, Trash2, Undo2, Upload, X, ZoomIn, ZoomOut } from 'lucide-react'
import { PageEditor } from './PageEditor'
import { LinePanel } from './LinePanel'
import { useWorkbench } from './useWorkbench'
import type { Model } from './types'

const statusNames: Record<Model['status'], string> = {
  offline: 'Offline', unloaded: 'Niezaładowany', ready: 'Gotowy', loading: 'Ładowanie', error: 'Błąd',
}

function ModelSelect({ label, models, value, disabled, onChange }: {
  label: string; models: Model[]; value: string; disabled: boolean; onChange: (id: string) => void
}) {
  const model = models.find(item => item.id === value)
  return <div className="model-control">
    <label><span className="section-label">{label}</span>
      <select aria-label={label} value={value} disabled={disabled || !models.length} onChange={event => onChange(event.target.value)}>
        {!models.length && <option value="">Ładowanie…</option>}
        {models.map(item => <option key={item.id} value={item.id}>{item.name}{item.remote ? ' · zdalny' : ''}</option>)}
      </select>
    </label>
    {model && <span className={`model-status ${model.status}`} title={`${model.message}\n${model.url}`}>
      <span className="status-dot" />{statusNames[model.status]}{model.remote && ' · zdalny'}
    </span>}
  </div>
}

export default function App() {
  const workbench = useWorkbench()
  const input = useRef<HTMLInputElement>(null)
  const [mode, setMode] = useState<'select' | 'draw'>('select')
  const [zoom, setZoom] = useState(1)
  const [exportFormat, setExportFormat] = useState<ExportFormat>('txt')
  const [dragging, setDragging] = useState(false)
  const { document, page, busy, selected, job } = workbench
  const pageIndex = document?.pages.findIndex(item => item.id === page?.id) ?? 0
  const detector = workbench.models.find(model => model.id === workbench.detector)
  const ocr = workbench.models.find(model => model.id === workbench.ocr)
  const activeJob = job && ['queued', 'running'].includes(job.status)
  const modelsReady = detector && ocr && detector.status !== 'offline' && ocr.status !== 'offline'

  function changePage(id: string) { workbench.selectPage(id); setZoom(1); setMode('select') }

  return <div className={`application ${dragging ? 'dragging' : ''}`}
    onDragOver={event => { if (!event.dataTransfer.types.includes('Files')) return; event.preventDefault(); setDragging(true) }}
    onDragLeave={event => { if (!event.currentTarget.contains(event.relatedTarget as Node)) setDragging(false) }}
    onDrop={event => { event.preventDefault(); setDragging(false); if (!busy) void workbench.upload(event.dataTransfer.files[0]) }}>
    <input ref={input} className="file-input" type="file" accept=".pdf,.png,.jpg,.jpeg,.tif,.tiff,.bmp"
      disabled={busy} onChange={event => { void workbench.upload(event.target.files?.[0]); event.target.value = '' }} />
    <header className="app-header">
      <a className="brand" href="/" aria-label="Linia OCR"><span className="brand-name">Linia</span><span className="brand-sub">transkrypcja dokumentów</span></a>
      <div className="header-meta"><span className="local-dot" /> Dane zostają na tym komputerze</div>
    </header>

    <div className="app-body">
      <aside className="document-sidebar">
        <div className="sidebar-title"><h2>Dokumenty</h2><span className="count">{workbench.documents.length}</span></div>
        <button className="upload-button" disabled={busy} onClick={() => input.current?.click()}>
          {workbench.importing ? <Loader2 size={17} className="spinning" /> : <Plus size={17} />} Dodaj dokument
        </button>
        <div className="document-list">
          {workbench.documents.map(item => <button key={item.id} className={`document-row ${item.id === document?.id ? 'active' : ''}`}
            disabled={busy} onClick={() => { void workbench.open(item.id); setZoom(1); setMode('select') }} title={item.name}>
            <FileText size={18} /><span><strong>{item.name}</strong><small>{item.page_count} {item.page_count === 1 ? 'strona' : 'stron'}</small></span>
          </button>)}
          {!workbench.documents.length && <p className="sidebar-empty">Brak dokumentów</p>}
        </div>
        <div className="sidebar-footer"><Layers2 size={15} /><span>Zapis lokalny, bez chmury</span></div>
      </aside>

      <main className="main-workspace">
        <section className="model-bar" aria-label="Modele przetwarzania">
          <ModelSelect label="Model detekcji" models={workbench.models.filter(model => model.kind === 'detector')}
            value={workbench.detector} disabled={busy} onChange={workbench.setDetector} />
          <div className="model-separator" />
          <ModelSelect label="Model OCR" models={workbench.models.filter(model => model.kind === 'ocr')}
            value={workbench.ocr} disabled={busy} onChange={workbench.setOcr} />
          <button className="icon-button refresh-models" aria-label="Odśwież status modeli" title="Odśwież status modeli"
            disabled={workbench.refreshing} onClick={() => void workbench.refreshModels()}><RefreshCw size={17} className={workbench.refreshing ? 'spinning' : ''} /></button>
        </section>

        {workbench.error && <div className="error-banner" role="alert"><span>{workbench.error}</span>
          <button className="icon-button" aria-label="Zamknij komunikat" onClick={() => workbench.setError('')}><X size={16} /></button></div>}

        {!document || !page ? <div className="empty-workspace">
          <div className="empty-sheet" aria-hidden="true"><span /><span /><span /><span /></div>
          <h1>{workbench.importing ? 'Importowanie dokumentu…' : 'Brak otwartego dokumentu'}</h1>
          <p>Dodaj skan lub PDF. Linie możesz wykryć modelem albo zaznaczyć ręcznie, a potem poprawić ich tekst.</p>
          <button className="primary" disabled={busy} onClick={() => input.current?.click()}><Upload size={16} /> Wybierz dokument</button>
          <span className="file-types">PDF / PNG / JPG / TIFF · do 25 MB</span>
        </div> : <>
          <div className="document-heading">
            <div className="document-name"><h1>{document.name}</h1>
              <p>{document.pages.length} {document.pages.length === 1 ? 'strona' : 'stron'} · {page.lines.length} linii na tej stronie</p></div>
            <div className="document-commands">
              <span className="save-state">{workbench.saving ? <><Loader2 size={13} className="spinning" /> Zapisuję…</> : workbench.saved ? <><Check size={13} /> Zapisano lokalnie</> : <><Check size={13} /> Zapis lokalny</>}</span>
              <div className="export-control"><select aria-label="Format eksportu" value={exportFormat} onChange={event => {
                const format = event.target.value
                if (format === 'txt' || format === 'layout' || format === 'json') setExportFormat(format)
              }}><option value="txt">TXT</option><option value="layout">TXT z układem</option><option value="json">JSON</option></select>
                <button className="icon-button" title="Eksportuj dokument" aria-label="Eksportuj dokument"
                  disabled={Boolean(workbench.exporting || workbench.importing || activeJob)} onClick={() => void workbench.exportDocument(exportFormat)}><Download size={17} /></button></div>
              <button className="icon-button danger" disabled={busy} title="Usuń dokument" aria-label="Usuń dokument" onClick={() => void workbench.removeDocument()}><Trash2 size={17} /></button>
            </div>
          </div>

          <div className="processing-bar">
            <div className="page-navigation">
              <button className="icon-button" aria-label="Poprzednia strona" disabled={busy || pageIndex === 0} onClick={() => changePage(document.pages[pageIndex - 1].id)}><ChevronLeft size={17} /></button>
              <select aria-label="Strona dokumentu" disabled={busy} value={page.id} onChange={event => changePage(event.target.value)}>
                {document.pages.map(item => <option key={item.id} value={item.id}>Strona {item.number} / {document.pages.length}</option>)}
              </select>
              <button className="icon-button" aria-label="Następna strona" disabled={busy || pageIndex >= document.pages.length - 1} onClick={() => changePage(document.pages[pageIndex + 1].id)}><ChevronRight size={17} /></button>
            </div>
            <div className="processing-actions">
              <button className="secondary" disabled={busy || (!page.has_pdf_text && !modelsReady)} onClick={() => void workbench.run('auto')}>
                <ScanLine size={16} /> Przetwórz tę stronę</button>
              <button className="primary" disabled={busy || (needsModels(document.pages) && !modelsReady)}
                onClick={() => void workbench.run('auto', { wholeDocument: true })}>
                <Layers2 size={16} /> Przetwórz cały dokument</button>
            </div>
            <div className="processing-actions manual-actions" role="group" aria-label="Ręczne operacje na bieżącej stronie">
              <button className="secondary" disabled={busy || !detector || detector.status === 'offline'} onClick={() => void workbench.run('detect')}><SquareDashed size={16} /> Detekcja</button>
              <button className="secondary" disabled={busy || !page.lines.length || !ocr || ocr.status === 'offline'} onClick={() => void workbench.run('recognize')}><ScanText size={16} /> OCR</button>
            </div>
          </div>

          {job && (activeJob || job.status === 'done') && <div className="job-progress" role="status">
            {activeJob ? <Loader2 size={14} className="spinning" /> : <Check size={14} />}
            <span>{jobStage(job)}</span>
            <progress aria-label="Ukończone strony" max={Math.max(1, job.total)} value={job.completed} />
            <span>{job.completed}/{job.total || 1}</span></div>}

          <div className="editing-workspace">
            <section className="page-area" aria-label="Edytor strony">
              <div className="editor-toolbar">
                <div className="tool-group">
                  <button className={`icon-button ${mode === 'select' ? 'tool-active' : ''}`} title="Zaznacz linię" aria-label="Zaznacz linię" aria-pressed={mode === 'select'} disabled={busy} onClick={() => setMode('select')}><MousePointer2 size={17} /></button>
                  <button className={`icon-button ${mode === 'draw' ? 'tool-active' : ''}`} title="Dodaj linię" aria-label="Dodaj linię" aria-pressed={mode === 'draw'} disabled={busy} onClick={() => setMode('draw')}><FilePlus2 size={17} /></button>
                </div>
                <div className="tool-group">
                  <button className="icon-button" title="Cofnij" aria-label="Cofnij" disabled={busy || !workbench.history.length} onClick={() => void workbench.undo()}><Undo2 size={17} /></button>
                  <button className="icon-button" title="Ponów" aria-label="Ponów" disabled={busy || !workbench.future.length} onClick={() => void workbench.undo(true)}><Redo2 size={17} /></button>
                </div>
                <div className="zoom-controls">
                  <button className="icon-button" title="Pomniejsz" aria-label="Pomniejsz" disabled={zoom <= 0.5} onClick={() => setZoom(value => Math.max(0.5, value - 0.25))}><ZoomOut size={17} /></button>
                  <span>{Math.round(zoom * 100)}%</span>
                  <button className="icon-button" title="Powiększ" aria-label="Powiększ" disabled={zoom >= 3} onClick={() => setZoom(value => Math.min(3, value + 0.25))}><ZoomIn size={17} /></button>
                  <button className="icon-button" title="Dopasuj stronę" aria-label="Dopasuj stronę" onClick={() => setZoom(1)}><Maximize size={16} /></button>
                </div>
              </div>
              <PageEditor documentId={document.id} page={page} selectedId={workbench.selectedId} mode={mode} zoom={zoom} disabled={busy}
                onSelect={workbench.setSelectedId} onCreate={bbox => { void workbench.addLine(bbox); setMode('select') }}
                onChange={(id, bbox) => void workbench.updateLines(lines => lines.map(line => line.id === id ? { ...line, bbox } : line))} />
              <div className="page-footer"><span><Focus size={13} /> {page.width} × {page.height} px</span><span>{page.lines.length} linii · strona {page.number}</span></div>
            </section>
            <LinePanel page={page} selected={selected} busy={busy} onSelect={workbench.setSelectedId}
              onText={text => workbench.updateLines(lines => lines.map(line => line.id === selected?.id ? { ...line, text } : line))}
              onRecognize={() => void workbench.run('recognize', { selectedOnly: true })}
              onDelete={() => { void workbench.updateLines(lines => lines.filter(line => line.id !== selected?.id)); workbench.setSelectedId(null) }} />
          </div>
        </>}
      </main>
    </div>
    {dragging && <div className="drop-overlay"><Upload size={38} /><strong>Dodaj dokument</strong></div>}
  </div>
}
import { jobStage, needsModels, type ExportFormat } from './processing'