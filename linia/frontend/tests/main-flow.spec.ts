// The main path through the app: upload → process → correct → undo →
// add a box → export → stages → delete. Models are the fake service.

import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { expect, test, type Page } from '@playwright/test'

// The main button of the top bar (its label changed over time, its place did not).
function processButton(page: Page) {
  return page.locator('.split-button .primary').first()
}

const SAMPLE = fileURLToPath(new URL('./sample.png', import.meta.url))

test('main flow', async ({ page }) => {
  await page.goto('/')

  // upload
  await page.getByTestId('upload-input').setInputFiles(SAMPLE)
  await expect(page.locator('.document-row', { hasText: 'sample.png' })).toBeVisible()
  await expect(page.getByText('Brak tekstu')).toBeVisible()

  // process the whole document with the fake models
  await processButton(page).click()
  await expect(page.locator('.text-line', { hasText: 'linia 1' })).toBeVisible()
  await expect(page.locator('.text-line', { hasText: 'linia 2' })).toBeVisible()
  await expect(page.getByText('Przetwarzanie zakończone')).toBeVisible()

  // the recognised text can be selected on the scan itself
  const layerLines = page.locator('.text-layer-line')
  await expect(layerLines).toHaveCount(2)
  await layerLines.first().hover()
  await expect(page.locator('.text-line', { hasText: 'linia 1' })).toHaveClass(/highlighted/)
  const first = await layerLines.first().boundingBox()
  const second = await layerLines.nth(1).boundingBox()
  if (first === null || second === null) {
    throw new Error('the text layer is not on screen')
  }
  await page.mouse.move(first.x + 1, first.y + first.height / 2)
  await page.mouse.down()
  await page.mouse.move(second.x + second.width - 1, second.y + second.height / 2, { steps: 5 })
  await page.mouse.up()
  const selected = await page.evaluate(() => String(window.getSelection()))
  expect(selected).toContain('\n')
  expect(selected.replace(/\s+/g, ' ').trim()).toBe('linia 1 linia 2')
  await page.evaluate(() => window.getSelection()!.removeAllRanges())

  // processing again asks first, because it would replace the lines
  await processButton(page).click()
  await expect(page.getByRole('dialog')).toContainText('zastąpi istniejące ramki')
  await page.getByRole('button', { name: 'Anuluj' }).click()
  await expect(page.getByRole('dialog')).toHaveCount(0)

  // correct a line in the text column
  await page.locator('.text-line', { hasText: 'linia 1' }).click()
  const editor = page.getByLabel('Tekst linii')
  await editor.fill('poprawione')
  await editor.press('Enter')
  const corrected = page.locator('.text-line', { hasText: 'poprawione' })
  await expect(corrected).toHaveClass(/corrected/)

  // undo brings the model's text back
  await page.keyboard.press('ControlOrMeta+z')
  await expect(page.locator('.text-line', { hasText: 'linia 1' })).toBeVisible()
  await expect(page.locator('.text-line', { hasText: 'poprawione' })).toHaveCount(0)

  // draw a new box in edit mode: an empty line appears in the text
  await page.getByRole('button', { name: 'Edytuj' }).click()
  const canvas = page.locator('.scan-page canvas').first()
  const box = await canvas.boundingBox()
  if (box === null) {
    throw new Error('the scan is not on screen')
  }
  await page.mouse.move(box.x + box.width * 0.1, box.y + box.height * 0.8)
  await page.mouse.down()
  await page.mouse.move(box.x + box.width * 0.5, box.y + box.height * 0.9, { steps: 5 })
  await page.mouse.up()
  await expect(page.locator('.text-line')).toHaveCount(3)
  await expect(page.getByText('(pusta linia)')).toBeVisible()
  await page.getByRole('button', { name: 'Edytuj' }).click()

  // export as plain text
  await page.getByRole('button', { name: 'Eksport' }).click()
  const downloadPromise = page.waitForEvent('download')
  await page.getByText('Tekst (TXT)').click()
  const download = await downloadPromise
  const exported = readFileSync(await download.path(), 'utf-8')
  expect(exported).toContain('linia 1')
  expect(exported).toContain('linia 2')

  // stages: five tiles, and the crops of the lines with their text
  await page.getByRole('button', { name: 'Etapy' }).click()
  await expect(page.locator('.stage-tile')).toHaveCount(5)
  await expect(page.locator('.stage-tile img').first()).toBeVisible()
  await page.getByRole('button', { name: /Wycinki linii/ }).click()
  await expect(page.locator('.crop-row')).toHaveCount(3)
  await expect(page.locator('.crop-row', { hasText: 'linia 2' })).toBeVisible()

  // delete the document
  await page.locator('.document-row', { hasText: 'sample.png' }).hover()
  await page.getByTitle('Usuń dokument').click()
  await page.getByRole('dialog').getByRole('button', { name: 'Usuń' }).click()
  await expect(page.locator('.document-row')).toHaveCount(0)
  await expect(page.getByText('Wybierz dokument z listy')).toBeVisible()
})
