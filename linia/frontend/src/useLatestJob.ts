// The newest processing job of the open document, checked every second while
// it runs. Each finished page and the end of the job reload the document, so
// the text appears page by page.

import { useEffect, useRef, useState } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { listJobs } from './api'
import type { Job } from './types'

export function isActive(job: Job): boolean {
  return job.status === 'queued' || job.status === 'running'
}

export function useLatestJob(documentId: string | null, onFinished: (job: Job) => void) {
  const queryClient = useQueryClient()
  // The job we follow: one we started, or one that was already running when the document was opened.
  const [watchedId, setWatchedId] = useState<string | null>(null)
  const lastCompleted = useRef(0)

  const query = useQuery({
    queryKey: ['jobs', documentId],
    queryFn: () => listJobs(documentId as string),
    enabled: documentId !== null,
    refetchInterval: (current) => {
      const jobs = current.state.data
      if (jobs !== undefined && jobs.length > 0 && isActive(jobs[0])) {
        return 1000
      }
      if (watchedId !== null) {
        return 1000 // just started: the first answer may still show the previous job
      }
      return false
    },
  })

  let latest: Job | null = null
  if (query.data !== undefined && query.data.length > 0) {
    latest = query.data[0]
  }

  useEffect(() => {
    if (latest === null) {
      return
    }
    if (isActive(latest) && watchedId !== latest.id) {
      setWatchedId(latest.id)
      lastCompleted.current = latest.completed
      return
    }
    if (latest.id !== watchedId) {
      return
    }
    if (latest.completed !== lastCompleted.current) {
      lastCompleted.current = latest.completed
      queryClient.invalidateQueries({ queryKey: ['document', documentId] })
    }
    if (!isActive(latest)) {
      setWatchedId(null)
      queryClient.invalidateQueries({ queryKey: ['document', documentId] })
      onFinished(latest)
    }
  }, [latest, watchedId, documentId, queryClient, onFinished])

  function watch(job: Job) {
    lastCompleted.current = 0
    setWatchedId(job.id)
    queryClient.invalidateQueries({ queryKey: ['jobs', documentId] })
  }

  return { job: latest, watch: watch }
}
