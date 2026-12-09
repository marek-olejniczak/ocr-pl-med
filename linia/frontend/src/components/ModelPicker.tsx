// Choosing the detection or OCR model. The button shows the chosen model and
// its status; the menu lists all models of that kind, with "Załaduj" for
// those not loaded yet.

import { useMenu } from '../useMenu'
import type { CorrectorStatus, Model } from '../types'

const STATUS_TEXT: Record<string, string> = {
  offline: 'niedostępny',
  unloaded: 'niezaładowany',
  loading: 'ładowanie…',
  ready: 'gotowy',
  error: 'błąd',
}

type Props = {
  kind: 'detector' | 'ocr'
  models: Model[]
  selectedId: string | null
  loadingIds: string[]
  onSelect: (modelId: string) => void
  onLoad: (modelId: string) => void
  // only for OCR: the post-OCR corrector switch
  corrector?: CorrectorStatus
  postprocess?: boolean
  onTogglePostprocess?: () => void
  // only for detectors: the switch for the team's image preprocessing
  photometric?: boolean
  onTogglePhotometric?: () => void
}

export default function ModelPicker(props: Props) {
  const menu = useMenu()

  const models: Model[] = []
  let selected: Model | null = null
  for (const model of props.models) {
    if (model.kind === props.kind) {
      models.push(model)
      if (model.id === props.selectedId) {
        selected = model
      }
    }
  }

  let label = 'Detekcja'
  if (props.kind === 'ocr') {
    label = 'OCR'
  }
  let name = 'wybierz model'
  let status = 'offline'
  if (selected !== null) {
    name = selected.name
    status = statusOf(selected, props.loadingIds)
  }

  return (
    <div className="menu-anchor" ref={menu.ref}>
      <button className="model-button" onClick={() => menu.setOpen(!menu.open)}
              title={selected ? selected.message : 'Wybierz model'}>
        <span className={'status-dot ' + status} />
        <small>{label}</small>{name}
        {props.postprocess && props.corrector?.available && <small>+ korekta</small>}
        {selected?.photometric && props.photometric === false && <small>bez przeróbki</small>}
      </button>
      {menu.open && (
        <div className="menu glass">
          <h6>{props.kind === 'ocr' ? 'Model OCR' : 'Model detekcji linii'}</h6>
          {models.length === 0 && <div className="menu-item">Brak modeli w katalogu</div>}
          {models.map((model) => {
            const modelStatus = statusOf(model, props.loadingIds)
            const canLoad = modelStatus === 'unloaded' || modelStatus === 'error'
            let className = 'menu-item'
            if (model.id === props.selectedId) {
              className += ' selected'
            }
            return (
              <div key={model.id} className={className} role="button"
                   onClick={() => { props.onSelect(model.id); menu.setOpen(false) }}>
                <span className={'status-dot ' + modelStatus} />
                <span className="grow">
                  {model.name} {model.remote && <span className="tag">zdalny</span>}
                  <small>{STATUS_TEXT[modelStatus]}</small>
                </span>
                {canLoad && (
                  <button className="secondary" onClick={(event) => { event.stopPropagation(); props.onLoad(model.id) }}>
                    Załaduj
                  </button>
                )}
              </div>
            )
          })}
          {props.onTogglePhotometric !== undefined && selected?.photometric && (
            <>
              <div className="menu-separator" />
              <label className="menu-item">
                <input type="checkbox" checked={props.photometric === true} onChange={props.onTogglePhotometric} />
                <span className="grow">
                  Przeróbka obrazu
                  <small>przygotowanie zespołu: usuwa kratkę, zostawia samo pismo (czarno-białe); wyłączone: zwykły skan</small>
                </span>
              </label>
            </>
          )}
          {props.corrector !== undefined && (
            <>
              <div className="menu-separator" />
              <label className="menu-item" title={props.corrector.message}>
                <input type="checkbox" checked={props.postprocess === true}
                       disabled={!props.corrector.available} onChange={props.onTogglePostprocess} />
                <span className="grow">
                  Korekta po OCR
                  <small>
                    {props.corrector.available
                      ? 'słownik i typowe pomyłki Suryi; nie rusza ręcznych poprawek ani tekstu z PDF'
                      : props.corrector.message}
                  </small>
                </span>
              </label>
            </>
          )}
        </div>
      )}
    </div>
  )
}

// While our own load request runs, show "loading" even if the server has not said so yet.
function statusOf(model: Model, loadingIds: string[]): string {
  if (loadingIds.includes(model.id)) {
    return 'loading'
  }
  return model.status
}
