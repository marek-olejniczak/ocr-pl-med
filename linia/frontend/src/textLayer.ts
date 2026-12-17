// Where the invisible text over the scan goes (see components/TextLayer.tsx).
//
// Each line's text is put on its box, so the user can select it on the scan
// like in a PDF after OCR. The models give only the box of a whole line, not
// of single letters, so the text is spread evenly over the box.

import type { Line } from './types'

// The text takes this part of the height of one row of the box.
export const FONT_SHARE = 0.8

export type TextLayerLine = {
  lineId: string
  rows: string[] // the line's text split at '\n'
  left: number // screen pixels
  top: number
  width: number
  height: number
  fontSize: number // screen pixels, for one row
}

// The lines that have text, in the page's order, placed for the given zoom.
export function textLayerLines(lines: Line[], scale: number): TextLayerLine[] {
  const result: TextLayerLine[] = []
  for (const line of lines) {
    if (line.text.trim() === '') {
      continue
    }
    const rows = line.text.split('\n')
    const height = line.bbox[3] * scale
    result.push({
      lineId: line.id,
      rows: rows,
      left: line.bbox[0] * scale,
      top: line.bbox[1] * scale,
      width: line.bbox[2] * scale,
      height: height,
      fontSize: (height / rows.length) * FONT_SHARE,
    })
  }
  return result
}
