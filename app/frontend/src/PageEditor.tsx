import { useEffect, useRef, useState } from 'react'
import { Image as CanvasImage, Layer, Rect, Stage, Transformer } from 'react-konva'
import type Konva from 'konva'
import type { Bbox, Line, Page } from './types'

interface Props {
  documentId: string
  page: Page
  selectedId: string | null
  mode: 'select' | 'draw'
  zoom: number
  disabled: boolean
  onSelect: (id: string | null) => void
  onCreate: (bbox: Bbox) => void
  onChange: (id: string, bbox: Bbox) => void
}

function Box({ line, selected, scale, disabled, onSelect, onChange }: {
  line: Line; selected: boolean; scale: number; disabled: boolean
  onSelect: () => void; onChange: (bbox: Bbox) => void
}) {
  const shape = useRef<Konva.Rect>(null)
  const transformer = useRef<Konva.Transformer>(null)
  const [left, top, width, height] = line.bbox
  useEffect(() => {
    if (selected && shape.current && transformer.current) {
      transformer.current.nodes([shape.current])
      transformer.current.getLayer()?.batchDraw()
    }
  }, [selected])
  return <>
    <Rect ref={shape} x={left} y={top} width={width} height={height}
      stroke={selected ? '#2b4a6f' : line.stale ? '#9c6f22' : '#5d7b9c'}
      strokeWidth={(selected ? 2 : 1.25) / scale} fill={selected ? '#2b4a6f1a' : '#5d7b9c0a'}
      draggable={selected && !disabled} onClick={onSelect} onTap={onSelect}
      onDragEnd={event => {
        onChange([event.target.x(), event.target.y(), width, height])
        event.target.position({ x: left, y: top })
      }}
      onTransformEnd={() => {
        const node = shape.current!
        const bbox: Bbox = [node.x(), node.y(), Math.max(2, node.width() * node.scaleX()), Math.max(2, node.height() * node.scaleY())]
        node.scale({ x: 1, y: 1 })
        node.position({ x: left, y: top })
        node.size({ width, height })
        onChange(bbox)
      }} />
    {selected && !disabled && <Transformer ref={transformer} rotateEnabled={false}
      flipEnabled={false} anchorSize={7} borderStroke="#2b4a6f" anchorStroke="#2b4a6f"
      boundBoxFunc={(previous, next) => next.width < 5 || next.height < 5 ? previous : next} />}
  </>
}

export function PageEditor(props: Props) {
  const host = useRef<HTMLDivElement>(null)
  const stage = useRef<Konva.Stage>(null)
  const [image, setImage] = useState<HTMLImageElement>()
  const [imageError, setImageError] = useState(false)
  const [fit, setFit] = useState(1)
  const [drawing, setDrawing] = useState<Bbox | null>(null)
  const origin = useRef<[number, number] | null>(null)
  const scale = fit * props.zoom

  useEffect(() => {
    setImage(undefined)
    setImageError(false)
    const asset = new window.Image()
    asset.onload = () => setImage(asset)
    asset.onerror = () => setImageError(true)
    asset.src = `/api/documents/${props.documentId}/pages/${props.page.id}/image`
    return () => { asset.onload = null; asset.onerror = null }
  }, [props.documentId, props.page.id])

  useEffect(() => {
    const element = host.current!
    const observer = new ResizeObserver(() => {
      setFit(Math.min((element.clientWidth - 48) / props.page.width, (element.clientHeight - 48) / props.page.height, 1))
    })
    observer.observe(element)
    return () => observer.disconnect()
  }, [props.page.width, props.page.height])

  function pointer(): [number, number] {
    const position = stage.current!.getPointerPosition()!
    return [Math.max(0, Math.min(props.page.width, position.x / scale)), Math.max(0, Math.min(props.page.height, position.y / scale))]
  }

  function clamp(bbox: Bbox): Bbox {
    const width = Math.min(props.page.width, bbox[2])
    const height = Math.min(props.page.height, bbox[3])
    return [Math.max(0, Math.min(props.page.width - width, bbox[0])),
      Math.max(0, Math.min(props.page.height - height, bbox[1])), width, height]
  }

  return <div ref={host} className={`page-surface ${props.mode === 'draw' ? 'drawing' : ''}`}>
    {imageError ? <p role="alert">Nie można wczytać strony.</p> : !image ? <p>Wczytywanie strony…</p> :
      <div className="paper" data-testid="page-canvas" style={{ width: props.page.width * scale, height: props.page.height * scale }}>
        <Stage ref={stage} width={props.page.width * scale} height={props.page.height * scale} scaleX={scale} scaleY={scale}
          onPointerDown={event => {
            if (props.disabled) return
            if (props.mode === 'draw') { origin.current = pointer(); setDrawing([...origin.current, 0, 0]) }
            else if (event.target === stage.current || event.target.getClassName() === 'Image') props.onSelect(null)
          }}
          onPointerMove={() => {
            if (!origin.current) return
            const [left, top] = origin.current
            const [right, bottom] = pointer()
            setDrawing([Math.min(left, right), Math.min(top, bottom), Math.abs(right - left), Math.abs(bottom - top)])
          }}
          onPointerUp={() => {
            if (drawing && drawing[2] >= 5 && drawing[3] >= 5) props.onCreate(drawing)
            origin.current = null
            setDrawing(null)
          }}
          onPointerCancel={() => { origin.current = null; setDrawing(null) }}>
          <Layer>
            <CanvasImage image={image} />
            {props.page.lines.map(line => <Box key={line.id} line={line}
              selected={props.selectedId === line.id} scale={scale} disabled={props.disabled || props.mode === 'draw'}
              onSelect={() => { if (!props.disabled && props.mode === 'select') props.onSelect(line.id) }}
              onChange={bbox => props.onChange(line.id, clamp(bbox))} />)}
            {drawing && <Rect x={drawing[0]} y={drawing[1]} width={drawing[2]} height={drawing[3]}
              stroke="#2b4a6f" fill="#2b4a6f14" strokeWidth={1.5 / scale} dash={[6 / scale, 4 / scale]} listening={false} />}
          </Layer>
        </Stage>
      </div>}
  </div>
}