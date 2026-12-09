import { expect, test } from 'vitest'
import { ApiError } from './api'
import { startWithConfirmations } from './processing'
import type { Job, JobRequest } from './types'

const JOB = { id: 'j' } as Job

test('asks once per confirmation and sends both flags', async () => {
  const sent: JobRequest[] = []
  const answers = [
    new ApiError(409, 'zastąpi ramki', 'replace_existing'),
    new ApiError(409, 'zdalny model', 'allow_remote'),
  ]
  async function start(request: JobRequest): Promise<Job> {
    sent.push(request)
    const error = answers.shift()
    if (error !== undefined) {
      throw error
    }
    return JOB
  }
  const asked: string[] = []
  async function ask(message: string) {
    asked.push(message)
    return true
  }

  const job = await startWithConfirmations(start, { action: 'auto' }, ask)

  expect(job).toBe(JOB)
  expect(asked).toEqual(['zastąpi ramki', 'zdalny model'])
  expect(sent[2]).toEqual({ action: 'auto', replace_existing: true, allow_remote: true })
})

test('stops when the user says no', async () => {
  let calls = 0
  async function start(): Promise<Job> {
    calls += 1
    throw new ApiError(409, 'zastąpi ramki', 'replace_existing')
  }

  const job = await startWithConfirmations(start, { action: 'detect' }, async () => false)

  expect(job).toBeNull()
  expect(calls).toBe(1)
})

test('other errors are passed on', async () => {
  async function start(): Promise<Job> {
    throw new ApiError(409, 'strona zmieniona', null)
  }

  await expect(startWithConfirmations(start, { action: 'detect' }, async () => true))
    .rejects.toThrow('strona zmieniona')
})
