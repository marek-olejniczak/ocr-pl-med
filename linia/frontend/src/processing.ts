// Starting a processing job, with the confirmations the backend may ask for.
//
// The backend answers 409 with a `confirm` field when the job needs the user's
// consent first (replace existing boxes, send the image to a remote model).
// We show the backend's message; if the user agrees, we set that field to
// true and send the request again. One request can need two confirmations.

import { ApiError } from './api'
import type { Job, JobRequest } from './types'

const MAX_CONFIRMATIONS = 3 // more than the backend can ever ask for; stops a loop

export async function startWithConfirmations(
  start: (request: JobRequest) => Promise<Job>,
  request: JobRequest,
  ask: (message: string) => Promise<boolean>,
): Promise<Job | null> {
  let current: JobRequest = { ...request }

  for (let attempt = 0; attempt <= MAX_CONFIRMATIONS; attempt++) {
    try {
      return await start(current)
    } catch (error) {
      const needsConsent = error instanceof ApiError && error.status === 409 && error.confirm !== null
      if (!needsConsent) {
        throw error
      }
      const agreed = await ask(error.message)
      if (!agreed) {
        return null
      }
      current = { ...current } // a copy, the caller's request stays as it was
      if (error.confirm === 'replace_existing') {
        current.replace_existing = true
      } else if (error.confirm === 'allow_remote') {
        current.allow_remote = true
      } else {
        throw error // a confirmation this version of the app does not know
      }
    }
  }
  throw new ApiError(409, 'Nie udało się uruchomić przetwarzania.', null)
}
