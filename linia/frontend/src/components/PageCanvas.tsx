// The scan of one page with its line boxes, drawn with react-konva (a canvas).
// Outside edit mode the invisible text layer lies on top (TextLayer), so the
// recognised text can be selected on the scan.
//
// Coordinates: line boxes are stored in pixels of the page image. On screen
// the page is drawn `scale` times bigger or smaller, so every value is
// multiplied by scale when drawing and divided by scale when the user moves
// or draws a box.

import { useEffect, useRef, useState } from 'react'
import type Konva from 'konva'
import { Image as KonvaImage, Layer, Rect, Stage, Transformer } from 'react-konva'
import { addBox, clampBox, moveBox } from '../lines'
import type { Line, Page } from '../types'
import TextLayer from './TextLayer'

const ACCENT = '#0a7aff'
const ACCENT_FILL = 'rgba(10, 122, 255, 0.12)'
const FAINT = 'rgba(10, 92, 210, 0.75)'
const MIN_NEW_BOX = 5 // pixels of the page; smaller drags are treated as clicks

type Props = {
  imageUrl: string
  page: Page
  scale: number
  showBoxes: boolean
  editMode: boolean
  hoveredLineId: string | null
  selectedLineId: string | null
  onHoverLine: (lineId: string | null) => void
  onSelectLine: (lineId: string | null) => void
  onChangeLines: (lines: Line[]) => void
}

export default function PageCanvas(props: Props) {
  const { page, scale } = props
  const image = useLoadedImage(props.imageUrl)
  const stageRef = useRef<Konva.Stage>(null)
  const transformerRef = useRef<Konva.Transformer>(null)
  // A box being drawn: where the drag started, and the box so far (page pixels).
  const drawStart = useRef<{ x: number; y: number } | null>(null)
  const [newBox, setNewBox] = useState<number[] | null>(null)

  // Attach the resize handles to the selected box.
  useEffect(() => {
    const transformer = transformerRef.current
    const stage = stageRef.current
    if (transformer === null || stage === null) {
      return
    }
    let node = null
    if (props.editMode && props.selectedLineId !== null) {
      node = stage.findOne('#box-' + props.selectedLineId)
    }
    if (node) {
      transformer.nodes([node])
    } else {
      transformer.nodes([])
    }
  }, [props.editMode, props.selectedLineId, page.lines, scale])

  function pointerOnPage(): { x: number; y: number } | null {
    const stage = stageRef.current
    if (stage === null) {
      return null
    }
    const pointer = stage.getPointerPosition()
    if (pointer === null) {
      return null
    }
    return { x: pointer.x / scale, y: pointer.y / scale }
  }

  // --- drawing a new box (edit mode, drag on an empty spot) -------------------

  function onMouseDown(event: Konva.KonvaEventObject<MouseEvent>) {
    if (!props.editMode) {
      return
    }
    // only on the page itself, not on a box or on the resize handles
    const onEmptySpot = event.target === stageRef.current || event.target.name() === 'page-image'
    if (!onEmptySpot) {
      return
    }
    props.onSelectLine(null)
    drawStart.current = pointerOnPage()
  }

  function onMouseMove() {
    const start = drawStart.current
    const point = pointerOnPage()
    if (start === null || point === null) {
      return
    }
    const x = Math.min(start.x, point.x)
    const y = Math.min(start.y, point.y)
    const width = Math.abs(point.x - start.x)
    const height = Math.abs(point.y - start.y)
    setNewBox([x, y, width, height])
  }

  function onMouseUp() {
    const box = newBox
    drawStart.current = null
    setNewBox(null)
    if (box === null || box[2] < MIN_NEW_BOX || box[3] < MIN_NEW_BOX) {
      return
    }
    props.onChangeLines(addBox(page.lines, clampBox(box, page.width, page.height)))
  }

  // --- moving and resizing a box ----------------------------------------------

  function onDragEnd(line: Line, event: Konva.KonvaEventObject<DragEvent>) {
    const node = event.target
    const bbox = [node.x() / scale, node.y() / scale, line.bbox[2], line.bbox[3]]
    props.onChangeLines(moveBox(page.lines, line.id, clampBox(bbox, page.width, page.height)))
  }

  function onTransformEnd(line: Line, event: Konva.KonvaEventObject<Event>) {
    // The handles change the box's scale; turn it back into width and height.
    const node = event.target
    const width = node.width() * node.scaleX()
    const height = node.height() * node.scaleY()
    node.scaleX(1)
    node.scaleY(1)
    const bbox = [node.x() / scale, node.y() / scale, width / scale, height / scale]
    props.onChangeLines(moveBox(page.lines, line.id, clampBox(bbox, page.width, page.height)))
  }

  let cursor = 'default'
  if (props.editMode) {
    cursor = 'crosshair'
  }

  return (
    <div className="scan-page" style={{ cursor: cursor }}>
      <Stage ref={stageRef} width={page.width * scale} height={page.height * scale}
             onMouseDown={onMouseDown} onMouseMove={onMouseMove} onMouseUp={onMouseUp}>
        <Layer>
          {image !== null && (
            <KonvaImage name="page-image" image={image} width={page.width * scale} height={page.height * scale} />
          )}
          {page.lines.map((line) => {
            const hovered = line.id === props.hoveredLineId
            const selected = line.id === props.selectedLineId
            let stroke = 'transparent'
            let fill = 'rgba(0, 0, 0, 0)' // invisible, but the mouse still finds the box
            if (props.showBoxes || props.editMode) {
              stroke = FAINT
            }
            if (hovered || selected) {
              stroke = ACCENT
              fill = ACCENT_FILL
            }
            return (
              <Rect key={line.id} id={'box-' + line.id}
                    x={line.bbox[0] * scale} y={line.bbox[1] * scale}
                    width={line.bbox[2] * scale} height={line.bbox[3] * scale}
                    stroke={stroke} strokeWidth={1.5} strokeScaleEnabled={false} fill={fill}
                    cornerRadius={2} draggable={props.editMode}
                    onMouseEnter={() => props.onHoverLine(line.id)}
                    onMouseLeave={() => props.onHoverLine(null)}
                    onMouseDown={() => { if (props.editMode) { props.onSelectLine(line.id) } }}
                    onDragEnd={(event) => onDragEnd(line, event)}
                    onTransformEnd={(event) => onTransformEnd(line, event)} />
            )
          })}
          {newBox !== null && (
            <Rect x={newBox[0] * scale} y={newBox[1] * scale} width={newBox[2] * scale}
                  height={newBox[3] * scale} stroke={ACCENT} strokeWidth={1.5} dash={[4, 3]} />
          )}
          <Transformer ref={transformerRef} rotateEnabled={false} keepRatio={false}
                       anchorSize={8} borderStroke={ACCENT} anchorStroke={ACCENT} />
        </Layer>
      </Stage>
      {!props.editMode && (
        <TextLayer lines={page.lines} scale={scale} onHoverLine={props.onHoverLine} />
      )}
    </div>
  )
}

// Load an image file into an <img> element that Konva can draw.
function useLoadedImage(url: string): HTMLImageElement | null {
  const [image, setImage] = useState<HTMLImageElement | null>(null)

  useEffect(() => {
    const element = new window.Image()
    element.onload = () => setImage(element)
    element.src = url
    return () => {
      element.onload = null
    }
  }, [url])

  return image
}
