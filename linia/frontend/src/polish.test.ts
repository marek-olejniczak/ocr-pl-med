import { expect, test } from 'vitest'
import { plural } from './polish'

test.each([
  [1, 'strona'], [2, 'strony'], [4, 'strony'], [5, 'stron'], [12, 'stron'], [22, 'strony'], [0, 'stron'],
])('%i -> %s', (count, word) => {
  expect(plural(count, 'strona', 'strony', 'stron')).toBe(word)
})
