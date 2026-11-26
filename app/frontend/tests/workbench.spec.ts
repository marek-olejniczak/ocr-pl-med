import { expect, test, type Page } from '@playwright/test'

async function simpleImage(page: Page) {
  const content = await page.evaluate(() => {
    const canvas = document.createElement('canvas')
    canvas.width = 200
    canvas.height = 300
    const context = canvas.getContext('2d')!
    context.fillStyle = 'white'
    context.fillRect(0, 0, 200, 300)
    return canvas.toDataURL('image/png').split(',')[1]
  })
  return Buffer.from(content, 'base64')
}

test('import, add a line, edit text, reload and export without models', async ({ page, request }) => {
  await page.goto('/')
  await expect(page.getByRole('heading', { name: 'Dokumenty', exact: true })).toBeVisible()
  const image = await page.evaluate(() => {
    const canvas = document.createElement('canvas')
    canvas.width = 600
    canvas.height = 800
    const context = canvas.getContext('2d')!
    context.fillStyle = '#ffffff'
    context.fillRect(0, 0, 600, 800)
    context.fillStyle = '#172423'
    context.font = '24px serif'
    context.fillText('Notatka kontrolna', 50, 90)
    context.fillText('Badanie przedmiotowe', 50, 140)
    return canvas.toDataURL('image/png').split(',')[1]
  })
  const name = `browser-${Date.now()}.png`
  const imported = page.waitForResponse(response => response.url().endsWith('/api/documents') && response.request().method() === 'POST')
  await page.locator('input[type=file]').setInputFiles({ name, mimeType: 'image/png', buffer: Buffer.from(image, 'base64') })
  const document = await (await imported).json()
  try {
    await expect(page.getByRole('heading', { name, exact: true })).toBeVisible()
    await expect(page.getByRole('button', { name: 'Dodaj linię' })).toBeEnabled()
    await page.getByRole('button', { name: 'Dodaj linię' }).click()
    const editor = page.getByTestId('page-canvas')
    const bounds = await editor.boundingBox()
    expect(bounds).not.toBeNull()
    await page.mouse.move(bounds!.x + bounds!.width * 0.1, bounds!.y + bounds!.height * 0.1)
    await page.mouse.down()
    await page.mouse.move(bounds!.x + bounds!.width * 0.8, bounds!.y + bounds!.height * 0.17, { steps: 8 })
    await page.mouse.up()
    const text = page.getByRole('textbox', { name: 'Tekst wybranej linii' })
    await expect(text).toBeVisible()
    await text.fill('Wynik po ręcznej korekcie')
    await page.getByRole('button', { name: 'Zapisz tekst' }).click()
    await expect(page.getByText('Zapisano lokalnie', { exact: true })).toBeVisible()
    await page.reload()
    await page.getByRole('button', { name: /Linia 1:/ }).click()
    await expect(text).toHaveValue('Wynik po ręcznej korekcie')
    await page.getByRole('button', { name: 'Usuń linię', exact: true }).click()
    await expect(page.getByRole('button', { name: 'Cofnij', exact: true })).toBeEnabled()
    await page.getByRole('button', { name: 'Cofnij', exact: true }).click()
    await page.getByRole('button', { name: /Linia 1:/ }).click()
    await expect(text).toHaveValue('Wynik po ręcznej korekcie')
    await page.getByRole('button', { name: 'Ponów', exact: true }).click()
    await expect(page.getByText('Brak wykrytych linii', { exact: true })).toBeVisible()
    await page.getByRole('button', { name: 'Cofnij', exact: true }).click()
    await page.getByRole('button', { name: /Linia 1:/ }).click()
    const exported = await request.get(`/api/documents/${document.id}/export?format=txt`)
    expect(await exported.text()).toBe('Wynik po ręcznej korekcie')
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true)
    await page.screenshot({ path: `test-results/workbench-${test.info().project.name}.png`, fullPage: true })
  } finally {
    await request.delete(`/api/documents/${document.id}`)
  }
})

test('offline models show an honest status and never block the interface', async ({ page }) => {
  await page.route('**/api/models', route => route.fulfill({ json: [
    { id: 'detector', name: 'Detektor testowy', kind: 'detector', status: 'offline', remote: false, url: 'http://127.0.0.1:9', message: 'Usluga niedostepna.' },
    { id: 'ocr', name: 'OCR testowy', kind: 'ocr', status: 'offline', remote: false, url: 'http://127.0.0.1:9', message: 'Usluga niedostepna.' },
  ] }))
  await page.goto('/')
  await expect(page.getByLabel('Model detekcji')).toBeVisible()
  await expect(page.getByLabel('Model OCR')).toBeVisible()
  await expect(page.getByText('Offline', { exact: true }).first()).toBeVisible({ timeout: 15000 })
  await expect(page.getByRole('button', { name: 'Odśwież status modeli' })).toBeEnabled()
})

test('whole PDF processing works offline and shows the active page and stage', async ({ page }) => {
  const document = { id: 'pdf', name: 'Formularz.pdf', pages: [1, 2].map(number => ({
    id: `page-${number}`, number, width: 200, height: 300, revision: 0, lines: [], has_pdf_text: true,
  })) }
  await page.route('**/api/documents', route => route.fulfill({ json: [{ ...document, page_count: 2 }] }))
  await page.route('**/api/documents/pdf', route => route.fulfill({ json: document }))
  await page.route('**/api/models', route => route.fulfill({ json: [] }))
  await page.route('**/api/documents/pdf/jobs', route => route.fulfill({ status: 202, json: {
    id: 'pdf-job', status: 'queued', stage: 'queued', completed: 0, total: 2,
  } }))
  await page.route('**/api/jobs/pdf-job', route => route.fulfill({ json: {
    id: 'pdf-job', status: 'running', stage: 'reading_pdf', page_number: 2, completed: 1, total: 2,
  } }))
  await page.goto('/')
  const jobRequest = page.waitForRequest('**/api/documents/pdf/jobs')
  await page.getByRole('button', { name: 'Przetwórz cały dokument' }).click()
  expect((await jobRequest).postDataJSON()).toMatchObject({ action: 'auto', page_ids: [] })
  await expect(page.getByRole('status')).toContainText('Strona 2 · Odczyt warstwy PDF')
  await expect(page.getByRole('status')).toContainText('1/2')
  await expect(page.getByLabel('Format eksportu').getByRole('option', { name: 'TXT z układem' })).toBeAttached()
})

test('export waits for an in-flight manual text save', async ({ page, request }) => {
  const image = await simpleImage(page)
  const created = await request.post('/api/documents', { multipart: { file: { name: 'export-check.png', mimeType: 'image/png', buffer: image } } })
  const document = await created.json()
  const target = document.pages[0]
  await request.put(`/api/documents/${document.id}/pages/${target.id}/lines`, { data: { revision: 0, lines: [{ bbox: [0, 0, 1, 1], text: 'Original' }] } })
  await page.addInitScript(id => localStorage.setItem('linia-document', id), document.id)
  try {
    await page.goto('/')
    await page.getByRole('button', { name: 'Linia 1: Original' }).click()
    await page.route('**/lines', async route => {
      await new Promise(resolve => setTimeout(resolve, 600))
      await route.continue()
    })
    await page.getByRole('textbox', { name: 'Tekst wybranej linii' }).fill('Edited')
    const download = page.waitForEvent('download')
    await page.getByLabel('Eksportuj dokument', { exact: true }).click()
    const result = await download
    const stream = await result.createReadStream()
    const chunks: Buffer[] = []
    for await (const chunk of stream!) chunks.push(Buffer.from(chunk))
    expect(Buffer.concat(chunks).toString()).toBe('Edited')
  } finally { await request.delete(`/api/documents/${document.id}`) }
})

test('editor stays locked until a completed job document has refreshed', async ({ page, request }) => {
  const image = await simpleImage(page)
  const created = await request.post('/api/documents', { multipart: { file: { name: 'job-check.png', mimeType: 'image/png', buffer: image } } })
  const document = await created.json()
  const target = document.pages[0]
  await request.put(`/api/documents/${document.id}/pages/${target.id}/lines`, { data: { revision: 0, lines: [{ bbox: [0, 0, 1, 1], text: '' }] } })
  await page.addInitScript(id => localStorage.setItem('linia-document', id), document.id)
  await page.route('**/api/models', route => route.fulfill({ json: [
    { id: 'ocr', name: 'OCR test boundary', kind: 'ocr', status: 'ready', remote: false, url: 'http://localhost', message: '' },
  ] }))
  try {
    await page.goto('/')
    await page.getByRole('button', { name: 'Linia 1: brak tekstu' }).click()
    await page.route('**/jobs', route => route.fulfill({ status: 202, json: { id: 'ui-job', status: 'queued', total: 1, completed: 0 } }))
    await page.route('**/api/jobs/ui-job', route => route.fulfill({ json: { id: 'ui-job', status: 'done', total: 1, completed: 1 } }))
    let release!: () => void
    const gate = new Promise<void>(resolve => { release = resolve })
    let refreshed!: () => void
    const refreshStarted = new Promise<void>(resolve => { refreshed = resolve })
    await page.route(`**/api/documents/${document.id}`, async route => {
      refreshed()
      await gate
      await route.continue()
    })
    await page.getByRole('button', { name: 'OCR', exact: true }).click()
    await refreshStarted
    try { await expect(page.getByRole('textbox', { name: 'Tekst wybranej linii' })).toBeDisabled() }
    finally { release() }
    await expect(page.getByRole('textbox', { name: 'Tekst wybranej linii' })).toBeEnabled()
  } finally { await request.delete(`/api/documents/${document.id}`) }
})