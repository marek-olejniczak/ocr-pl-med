import { describe, expect, test } from 'vitest'
import { textLayerLines } from './textLayer'
import type { Line } from './types'

function line(id: string, text: string, bbox = [0, 0, 10, 10]): Line {
  return {
    id, bbox, text, original_text: text, ocr_text: null, score: null, source: 'auto',
    ocr_model: null, corrected: false, stale: false,
  }
}

describe('textLayerLines', () => {
  test('places a line on its box at the given scale', () => {
    const result = textLayerLines([line('a', 'abc', [10, 20, 100, 30])], 2)

    expect(result).toEqual([
      { lineId: 'a', rows: ['abc'], left: 20, top: 40, width: 200, height: 60, fontSize: 48 },
    ])
  })

  test('skips lines without text', () => {
    const lines = [line('a', 'a'), line('b', ''), line('c', '   '), line('d', 'b')]

    const result = textLayerLines(lines, 1)

    expect(result.map((item) => item.lineId)).toEqual(['a', 'd'])
  })

  test('splits a line with new lines into rows', () => {
    const result = textLayerLines([line('a', 'jeden\ndwa', [0, 0, 100, 40])], 1)

    expect(result[0].rows).toEqual(['jeden', 'dwa'])
    expect(result[0].fontSize).toBe(16)
  })
})
