// Small pure functions that change a page's list of lines.
// They never modify the list they get; they return a new one,
// so React notices the change.

import type { Line, LineEdit, LiniaDocument, Page } from './types'

const MIN_BOX_SIZE = 2

// Marks a line drawn in the browser that the backend has not seen yet.
const NEW_LINE_PREFIX = 'new-'
let newLineCounter = 0

export function isNewLine(line: Line): boolean {
  return line.id.startsWith(NEW_LINE_PREFIX)
}

export function toEdits(lines: Line[]): LineEdit[] {
  const edits: LineEdit[] = []
  for (const line of lines) {
    let id: string | null = line.id
    if (isNewLine(line)) {
      id = null
    }
    edits.push({ id: id, bbox: line.bbox, text: line.text })
  }
  return edits
}

export function replaceText(lines: Line[], lineId: string, text: string): Line[] {
  const result: Line[] = []
  for (const line of lines) {
    if (line.id === lineId) {
      result.push({ ...line, text: text })
    } else {
      result.push(line)
    }
  }
  return result
}

export function moveBox(lines: Line[], lineId: string, bbox: number[]): Line[] {
  const result: Line[] = []
  for (const line of lines) {
    if (line.id === lineId) {
      result.push({ ...line, bbox: bbox })
    } else {
      result.push(line)
    }
  }
  return result
}

export function addBox(lines: Line[], bbox: number[]): Line[] {
  newLineCounter += 1
  const line: Line = {
    id: NEW_LINE_PREFIX + newLineCounter,
    bbox: bbox,
    text: '',
    original_text: '',
    ocr_text: null,
    score: null,
    source: 'manual',
    ocr_model: null,
    corrected: false,
    stale: false,
  }
  return [...lines, line]
}

export function removeLine(lines: Line[], lineId: string): Line[] {
  const result: Line[] = []
  for (const line of lines) {
    if (line.id !== lineId) {
      result.push(line)
    }
  }
  return result
}

// Keep a box inside the page and at least MIN_BOX_SIZE pixels wide and tall.
export function clampBox(bbox: number[], pageWidth: number, pageHeight: number): number[] {
  let [x, y, width, height] = bbox
  x = Math.min(Math.max(0, x), pageWidth - MIN_BOX_SIZE)
  y = Math.min(Math.max(0, y), pageHeight - MIN_BOX_SIZE)
  width = Math.min(Math.max(MIN_BOX_SIZE, width), pageWidth - x)
  height = Math.min(Math.max(MIN_BOX_SIZE, height), pageHeight - y)
  return [x, y, width, height]
}

export function pageText(page: Page): string {
  const texts: string[] = []
  for (const line of page.lines) {
    texts.push(line.text)
  }
  return texts.join('\n')
}

// The same text as the TXT export: pages separated by an empty line.
export function documentText(document: LiniaDocument): string {
  const pages: string[] = []
  for (const page of document.pages) {
    pages.push(pageText(page))
  }
  return pages.join('\n\n')
}

export function countWords(document: LiniaDocument): number {
  let count = 0
  for (const page of document.pages) {
    for (const line of page.lines) {
      const words = line.text.split(/\s+/)
      for (const word of words) {
        if (word !== '') {
          count += 1
        }
      }
    }
  }
  return count
}
