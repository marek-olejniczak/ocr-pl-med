import { ChevronDown, Play } from 'lucide-react'
import { useMenu } from '../useMenu'
import type { JobAction, Page } from '../types'

type Props = {
  page: Page
  busy: boolean
  onRun: (action: JobAction, pageIds: string[]) => void
}

export default function ProcessButton({ page, busy, onRun }: Props) {
  const menu = useMenu()

  function run(action: JobAction, pageIds: string[]) {
    menu.setOpen(false)
    onRun(action, pageIds)
  }

  const thisPage = [page.id]
  const allPages: string[] = [] // empty list = the whole document

  return (
    <div className="menu-anchor split-button" ref={menu.ref}>
      <button className="primary" disabled={busy} onClick={() => run('pipeline', allPages)}>
        <Play size={13} fill="currentColor" />
        {busy ? 'Przetwarzanie…' : 'Wykryj i rozpoznaj dokument'}
      </button>
      <button className="primary more" disabled={busy} title="Więcej działań"
              onClick={() => menu.setOpen(!menu.open)}>
        <ChevronDown size={14} />
      </button>
      {menu.open && (
        <div className="menu glass">
          <h6>Cały dokument</h6>
          <button className="menu-item" onClick={() => run('detect', allPages)}>Wykryj linie</button>
          <button className="menu-item" onClick={() => run('recognize', allPages)}>Rozpoznaj tekst w ramkach</button>
          <div className="menu-separator" />
          <h6>Strona {page.number}</h6>
          <button className="menu-item" onClick={() => run('pipeline', thisPage)}>Wykryj i rozpoznaj stronę</button>
          {page.has_pdf_text && (
            <button className="menu-item" onClick={() => run('auto', thisPage)}>Użyj warstwy tekstowej PDF</button>
          )}
          <button className="menu-item" onClick={() => run('detect', thisPage)}>Wykryj linie</button>
          <button className="menu-item" onClick={() => run('recognize', thisPage)}>Rozpoznaj tekst w ramkach</button>
        </div>
      )}
    </div>
  )
}
