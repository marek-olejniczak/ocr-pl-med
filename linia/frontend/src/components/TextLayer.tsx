// The invisible text over the scan, so the recognised text can be selected
// with the mouse and copied, like in a PDF after OCR. Each line's text sits
// on its box and is stretched to the box's width; only the selection shows.
// Not drawn in edit mode, so the mouse can draw and move the boxes.

import { textLayerLines } from '../textLayer'
import type { Line } from '../types'

// The same font for measuring and for drawing, or the stretching is wrong.
const TEXT_FONT = 'Arial, sans-serif'

type Props = {
  lines: Line[]
  scale: number
  onHoverLine: (lineId: string | null) => void
}

export default function TextLayer(props: Props) {
  const items = textLayerLines(props.lines, props.scale)

  return (
    <div className="text-layer" style={{ fontFamily: TEXT_FONT }}>
      {items.map((item) => {
        const rowHeight = item.height / item.rows.length
        const style = {
          left: item.left,
          top: item.top,
          width: item.width,
          height: item.height,
          fontSize: item.fontSize,
          lineHeight: rowHeight + 'px',
        }
        return (
          <div key={item.lineId} className="text-layer-line" style={style}
               onMouseEnter={() => props.onHoverLine(item.lineId)}
               onMouseLeave={() => props.onHoverLine(null)}>
            {item.rows.map((row, index) => (
              <span key={index} className="text-layer-row"
                    style={{ transform: 'scaleX(' + stretch(row, item.fontSize, item.width) + ')' }}>
                {row}
              </span>
            ))}
          </div>
        )
      })}
    </div>
  )
}

// How much to stretch (or squeeze) a row of text so it fills its box's width.
function stretch(text: string, fontSize: number, boxWidth: number): number {
  const textWidth = measureText(text, fontSize)
  if (textWidth === 0) {
    return 1
  }
  return boxWidth / textWidth
}

// The width of a text in the layer's font, measured on a hidden canvas.
let measuringCanvas: HTMLCanvasElement | null = null

function measureText(text: string, fontSize: number): number {
  if (measuringCanvas === null) {
    measuringCanvas = document.createElement('canvas')
  }
  const context = measuringCanvas.getContext('2d')
  if (context === null) {
    return 0
  }
  context.font = fontSize + 'px ' + TEXT_FONT
  return context.measureText(text).width
}
