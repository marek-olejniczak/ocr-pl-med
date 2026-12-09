// Left panel: the list of documents (upload, open, delete) and the pages
// of the open document as thumbnails.

import { useRef } from 'react'
import { FileText, Image, Plus, Trash2 } from 'lucide-react'
import { pageImageUrl } from '../api'
import type { DocumentSummary, Job, LiniaDocument } from '../types'

type Props = {
  documents: DocumentSummary[]
  document: LiniaDocument | undefined
  selectedPageId: string | null
  job: Job | null
  uploading: boolean
  onOpen: (documentId: string) => void
  onUpload: (file: File) => void
  onDelete: (document: DocumentSummary) => void
  onSelectPage: (pageId: string) => void
}

export default function Sidebar(props: Props) {
  const fileInput = useRef<HTMLInputElement>(null)

  function onFileChosen(event: React.ChangeEvent<HTMLInputElement>) {
    const files = event.target.files
    if (files !== null && files.length > 0) {
      props.onUpload(files[0])
    }
    event.target.value = '' // so the same file can be chosen again
  }

  let openId: string | null = null
  if (props.document !== undefined) {
    openId = props.document.id
  }

  return (
    <aside className="sidebar glass">
      <div className="brand"><span className="brand-mark" />Linia</div>

      <h5>
        Dokumenty
        <button className="icon-button small" title="Dodaj skan lub PDF" disabled={props.uploading}
                onClick={() => fileInput.current?.click()}>
          <Plus size={15} />
        </button>
      </h5>
      <input ref={fileInput} type="file" hidden accept="image/*,.pdf,application/pdf"
             data-testid="upload-input" onChange={onFileChosen} />

      <div className="document-list">
        {props.uploading && <div className="document-row"><span /><span className="name">Wczytywanie…</span></div>}
        {props.documents.map((summary) => (
          <DocumentRow key={summary.id} summary={summary} selected={summary.id === openId}
                       onOpen={props.onOpen} onDelete={props.onDelete} />
        ))}
      </div>

      {props.document !== undefined && (
        <>
          <h5 style={{ marginTop: 14 }}>Strony</h5>
          <div className="thumbnails">
            {props.document.pages.map((page) => {
              let className = 'thumbnail'
              if (page.id === props.selectedPageId) {
                className += ' selected'
              }
              const working = props.job !== null && props.job.status === 'running'
                && props.job.page_number === page.number
              return (
                <button key={page.id} className={className} onClick={() => props.onSelectPage(page.id)}>
                  <img src={pageImageUrl(props.document!.id, page.id)} alt={`Strona ${page.number}`} loading="lazy" />
                  <span className="caption">
                    <b>{page.number}</b>
                    {working && <span>przetwarzanie…</span>}
                  </span>
                </button>
              )
            })}
          </div>
        </>
      )}
    </aside>
  )
}

type RowProps = {
  summary: DocumentSummary
  selected: boolean
  onOpen: (documentId: string) => void
  onDelete: (document: DocumentSummary) => void
}

function DocumentRow({ summary, selected, onOpen, onDelete }: RowProps) {
  let className = 'document-row'
  if (selected) {
    className += ' selected'
  }
  let icon = <Image size={16} />
  if (summary.name.toLowerCase().endsWith('.pdf')) {
    icon = <FileText size={16} />
  }

  return (
    <div className={className} role="button" tabIndex={0} onClick={() => onOpen(summary.id)}>
      {icon}
      <span className="name" title={summary.name}>{summary.name}</span>
      <span className="count">{summary.page_count}</span>
      <button className="icon-button small delete" title="Usuń dokument"
              onClick={(event) => { event.stopPropagation(); onDelete(summary) }}>
        <Trash2 size={13} />
      </button>
    </div>
  )
}
