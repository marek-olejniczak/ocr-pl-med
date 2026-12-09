import { describe, expect, test } from 'vitest'
import { addBox, clampBox, documentText, moveBox, removeLine, replaceText, toEdits } from './lines'
import type { LiniaDocument, Line, Page } from './types'

function line(id: string, text: string, bbox = [0, 0, 10, 10]): Line {
  return {
    id, bbox, text, original_text: text, ocr_text: null, score: null, source: 'auto',
    ocr_model: null, corrected: false, stale: false,
  }
}

function page(lines: Line[]): Page {
  return { id: 'p', number: 1, width: 100, height: 100, revision: 0, has_pdf_text: null, lines }
}

describe('toEdits', () => {
  test('keeps ids of saved lines and sends null for new ones', () => {
    const lines = addBox([line('a', 'tekst')], [5, 5, 20, 10])

    const edits = toEdits(lines)

    expect(edits).toEqual([
      { id: 'a', bbox: [0, 0, 10, 10], text: 'tekst' },
      { id: null, bbox: [5, 5, 20, 10], text: '' },
    ])
  })
})

describe('line changes', () => {
  test('replaceText changes only the chosen line', () => {
    const lines = replaceText([line('a', 'x'), line('b', 'y')], 'b', 'nowy')

    expect(lines[0].text).toBe('x')
    expect(lines[1].text).toBe('nowy')
  })

  test('moveBox and removeLine', () => {
    const moved = moveBox([line('a', 'x')], 'a', [1, 2, 3, 4])
    expect(moved[0].bbox).toEqual([1, 2, 3, 4])

    expect(removeLine([line('a', 'x'), line('b', 'y')], 'a').map((l) => l.id)).toEqual(['b'])
  })
})

describe('clampBox', () => {
  test('keeps the box inside the page', () => {
    expect(clampBox([-5, 10, 50, 20], 40, 100)).toEqual([0, 10, 40, 20])
  })

  test('gives a box at least 2 px on each side', () => {
    expect(clampBox([10, 10, 0, 0], 100, 100)).toEqual([10, 10, 2, 2])
  })
})

describe('documentText', () => {
  test('lines joined by new lines, pages by an empty line', () => {
    const document: LiniaDocument = {
      id: 'd', name: 'n', created_at: '',
      pages: [page([line('1', 'a'), line('2', 'b')]), page([line('3', 'c')])],
    }

    expect(documentText(document)).toBe('a\nb\n\nc')
  })
})
