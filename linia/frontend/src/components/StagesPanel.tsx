// "Etapy": what happens to the page on its way through the app, step by step.
//   1 the page as uploaded       2 after straightening      3 what the detector gets
//   4 the found boxes            5 each line as sent to OCR, with its text
// The images are made by the backend on request, from the stored page and its
// current lines, so they match what the models received.

import { useEffect, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { ApiError, fetchImage, getCropList, lineCropUrl, stageImageUrl } from '../api'
import { plural } from '../polish'
import type { LiniaDocument, Page, Stage } from '../types'

type StageKey = Stage | 'crops'

type StageInfo = {
  key: StageKey
  title: string
}

const STAGES: StageInfo[] = [
  { key: 'original', title: '1 · Oryginał' },
  { key: 'prepared', title: '2 · Po prostowaniu' },
  { key: 'detector_input', title: '3 · Wejście detektora' },
  { key: 'boxes', title: '4 · Ramki' },
  { key: 'crops', title: '5 · Wycinki linii' },
]

const NO_LINES = 'Brak linii – najpierw przetwórz stronę.'

type Props = {
  document: LiniaDocument
  page: Page
  detectorId: string | null
  photometric: boolean // the "Przeróbka obrazu" switch
}

type StageImage = {
  src: string | null // object URL of the loaded image
  error: string | null // why the stage is not available
}

export default function StagesPanel({ document, page, detectorId, photometric }: Props) {
  const [selected, setSelected] = useState<StageKey>('original')
  const hasLines = page.lines.length > 0

  function url(stage: Stage): string | null {
    if (stage === 'detector_input' && detectorId === null) {
      return null
    }
    if (stage === 'boxes' && !hasLines) {
      return null
    }
    return stageImageUrl(document.id, page.id, stage, detectorId, photometric, page.revision)
  }

  const images: Record<Stage, StageImage> = {
    original: useStageImage(url('original'), ''),
    prepared: useStageImage(url('prepared'), ''),
    detector_input: useStageImage(url('detector_input'), 'Wybierz model detekcji.'),
    boxes: useStageImage(url('boxes'), NO_LINES),
  }

  return (
    <div className="stages">
      <div className="stage-tiles">
        {STAGES.map((stage) => {
          let className = 'stage-tile'
          if (stage.key === selected) {
            className += ' selected'
          }
          let preview = null
          if (stage.key === 'crops') {
            const count = page.lines.length
            preview = <span>{hasLines ? `${count} ${plural(count, 'wycinek', 'wycinki', 'wycinków')}` : NO_LINES}</span>
          } else {
            const image = images[stage.key]
            if (image.error !== null) {
              className += ' unavailable'
              preview = <span>{image.error}</span>
            } else if (image.src === null) {
              preview = <span>Wczytywanie…</span>
            } else {
              preview = <img src={image.src} alt={stage.title} />
            }
          }
          return (
            <button key={stage.key} className={className} onClick={() => setSelected(stage.key)}>
              <span className="preview">{preview}</span>
              <b>{stage.title}</b>
            </button>
          )
        })}
      </div>

      <div className="stage-large">
        {selected === 'crops' && <CropList document={document} page={page} />}
        {selected !== 'crops' && <LargeImage image={images[selected]} />}
      </div>
    </div>
  )
}

function LargeImage({ image }: { image: StageImage }) {
  if (image.error !== null) {
    return <div className="stage-message">{image.error}</div>
  }
  if (image.src === null) {
    return <div className="stage-message">Wczytywanie…</div>
  }
  return <img src={image.src} alt="Podgląd etapu" />
}

function CropList({ document, page }: { document: LiniaDocument; page: Page }) {
  const crops = useQuery({
    queryKey: ['crops', document.id, page.id, page.revision],
    queryFn: () => getCropList(document.id, page.id),
  })

  if (crops.data === undefined) {
    return <div className="stage-message">Wczytywanie…</div>
  }
  if (crops.data.length === 0) {
    return <div className="stage-message">{NO_LINES}</div>
  }
  return (
    <div>
      {crops.data.map((crop) => (
        <div key={crop.line_id} className="crop-row">
          <img src={lineCropUrl(document.id, page.id, crop.line_id, page.revision)} alt="Wycinek linii" />
          <span>{crop.text === '' ? '(bez tekstu)' : crop.text}</span>
        </div>
      ))}
    </div>
  )
}

// Fetch one stage image. url null = the stage is not available, `reason` says why.
function useStageImage(url: string | null, reason: string): StageImage {
  const [image, setImage] = useState<StageImage>({ src: null, error: null })

  useEffect(() => {
    if (url === null) {
      setImage({ src: null, error: reason })
      return
    }
    setImage({ src: null, error: null })
    let objectUrl: string | null = null
    let cancelled = false

    fetchImage(url)
      .then((loaded) => {
        objectUrl = loaded
        if (cancelled) {
          URL.revokeObjectURL(loaded)
        } else {
          setImage({ src: loaded, error: null })
        }
      })
      .catch((error) => {
        if (cancelled) {
          return
        }
        let message = 'Nie udało się wczytać tego etapu.'
        if (error instanceof ApiError) {
          message = error.message
        }
        setImage({ src: null, error: message })
      })

    // When the page changes or the panel closes: stop and free the image memory.
    return () => {
      cancelled = true
      if (objectUrl !== null) {
        URL.revokeObjectURL(objectUrl)
      }
    }
  }, [url, reason])

  return image
}
