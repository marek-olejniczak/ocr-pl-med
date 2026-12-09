import { expect, test } from 'vitest'
import { PageHistory } from './history'

test('undo goes back to the revision before the edit', () => {
  const history = new PageHistory()
  history.recordEdit('p', 3)  // the edit turned revision 3 into 4

  expect(history.undoTarget('p')).toBe(3)
  expect(history.canRedo('p')).toBe(false)
})

test('redo goes forward to the revision that was undone', () => {
  const history = new PageHistory()
  history.recordEdit('p', 3)
  history.afterUndo('p', 4)  // undo was made at revision 4

  expect(history.canUndo('p')).toBe(false)
  expect(history.redoTarget('p')).toBe(4)
})

test('redo can be undone again', () => {
  const history = new PageHistory()
  history.recordEdit('p', 3)
  history.afterUndo('p', 4)  // now at 5 (= content of 3)
  history.afterRedo('p', 5)  // now at 6 (= content of 4)

  expect(history.undoTarget('p')).toBe(5)
})

test('a new edit clears redo', () => {
  const history = new PageHistory()
  history.recordEdit('p', 3)
  history.afterUndo('p', 4)
  history.recordEdit('p', 5)

  expect(history.canRedo('p')).toBe(false)
})

test('pages have separate histories', () => {
  const history = new PageHistory()
  history.recordEdit('a', 1)

  expect(history.canUndo('b')).toBe(false)
})
