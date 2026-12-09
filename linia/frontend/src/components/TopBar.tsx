// Top bar: document title with job progress, the view switch, the theme
// switch, and (passed in as children) the model pickers and the process button.

import type { ReactNode } from 'react'
import { Columns2, FileImage, Moon, Sun, Text } from 'lucide-react'
import type { Job, LiniaDocument } from '../types'

export type View = 'scan' | 'split' | 'text'

type Props = {
  document: LiniaDocument | undefined
  job: Job | null
  view: View
  dark: boolean
  onView: (view: View) => void
  onToggleDark: () => void
  children?: ReactNode
}

const STAGE_NAMES: Record<string, string> = {
  queued: 'w kolejce',
  preparing: 'przygotowanie',
  reading_pdf: 'odczyt tekstu z PDF',
  detecting: 'wykrywanie linii',
  recognizing: 'rozpoznawanie tekstu',
}

export function jobDescription(job: Job): string {
  let stage = STAGE_NAMES[job.stage]
  if (stage === undefined) {
    stage = job.stage
  }
  if (job.page_number !== null) {
    return `${stage} · strona ${job.page_number}`
  }
  return stage
}

export default function TopBar(props: Props) {
  let title = 'Linia'
  let subtitle = <span>Dodaj skan lub PDF, żeby zacząć</span>
  if (props.document !== undefined) {
    title = props.document.name
    const pageCount = props.document.pages.length
    subtitle = <span>{pageCount} {pagesWord(pageCount)}</span>
    const job = props.job
    if (job !== null && (job.status === 'queued' || job.status === 'running')) {
      let percent = 0
      if (job.total > 0) {
        percent = Math.round((job.completed / job.total) * 100)
      }
      subtitle = (
        <span>
          {pageCount} {pagesWord(pageCount)} ·
          <span className="progress"><i style={{ width: percent + '%' }} /></span>
          {jobDescription(job)}
        </span>
      )
    }
  }

  return (
    <div className="topbar">
      <div className="card glass title-card">
        <b>{title}</b>
        {subtitle}
      </div>
      <div className="spacer" />
      <div className="card glass">
        <div className="segmented">
          <ViewButton view="scan" current={props.view} onView={props.onView} icon={<FileImage size={14} />} label="Skan" />
          <ViewButton view="split" current={props.view} onView={props.onView} icon={<Columns2 size={14} />} label="Obok siebie" />
          <ViewButton view="text" current={props.view} onView={props.onView} icon={<Text size={14} />} label="Tekst" />
        </div>
        <button className="icon-button" title={props.dark ? 'Tryb jasny' : 'Tryb ciemny'} onClick={props.onToggleDark}>
          {props.dark ? <Sun size={16} /> : <Moon size={16} />}
        </button>
      </div>
      {props.children !== undefined && <div className="card glass">{props.children}</div>}
    </div>
  )
}

type ViewButtonProps = {
  view: View
  current: View
  onView: (view: View) => void
  icon: ReactNode
  label: string
}

function ViewButton({ view, current, onView, icon, label }: ViewButtonProps) {
  let className = ''
  if (view === current) {
    className = 'on'
  }
  return <button className={className} onClick={() => onView(view)}>{icon}{label}</button>
}

// Polish plural: 1 strona, 2-4 strony, 5+ stron (12-14 stron).
export function pagesWord(count: number): string {
  if (count === 1) {
    return 'strona'
  }
  const lastDigit = count % 10
  const lastTwo = count % 100
  if (lastDigit >= 2 && lastDigit <= 4 && (lastTwo < 12 || lastTwo > 14)) {
    return 'strony'
  }
  return 'stron'
}
