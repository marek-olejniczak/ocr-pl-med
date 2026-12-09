// A confirmation window in the app's style (instead of window.confirm).
//
// Usage:
//   const { ask, dialog } = useDialog()
//   const answer = await ask({ title: ..., message: ..., confirmLabel: ... })
//   if (answer === 'confirm') { ... }
// and put {dialog} somewhere in the returned JSX.

import { useEffect, useState } from 'react'

export type DialogOptions = {
  title: string
  message: string
  confirmLabel: string
  otherLabel?: string // an optional third choice, e.g. "Pomiń poprawione"
  danger?: boolean // red confirm button, for deleting
}

export type DialogAnswer = 'confirm' | 'other' | 'cancel'

type OpenDialog = {
  options: DialogOptions
  resolve: (answer: DialogAnswer) => void
}

export function useDialog() {
  const [open, setOpen] = useState<OpenDialog | null>(null)

  function ask(options: DialogOptions): Promise<DialogAnswer> {
    return new Promise((resolve) => {
      setOpen({ options: options, resolve: resolve })
    })
  }

  function answer(value: DialogAnswer) {
    if (open !== null) {
      open.resolve(value)
    }
    setOpen(null)
  }

  let dialog = null
  if (open !== null) {
    dialog = <Dialog options={open.options} onAnswer={answer} />
  }
  return { ask: ask, dialog: dialog }
}

function Dialog({ options, onAnswer }: { options: DialogOptions; onAnswer: (answer: DialogAnswer) => void }) {
  // Escape cancels, Enter confirms.
  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      if (event.key === 'Escape') {
        onAnswer('cancel')
      }
      if (event.key === 'Enter') {
        event.preventDefault()
        onAnswer('confirm')
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onAnswer])

  let confirmClass = 'primary'
  if (options.danger) {
    confirmClass = 'primary danger'
  }

  return (
    <div className="dialog-backdrop" onClick={() => onAnswer('cancel')}>
      <div className="dialog" role="dialog" aria-label={options.title} onClick={(event) => event.stopPropagation()}>
        <h2>{options.title}</h2>
        <p>{options.message}</p>
        <div className="buttons">
          <button className="secondary" onClick={() => onAnswer('cancel')}>Anuluj</button>
          {options.otherLabel !== undefined && (
            <button className="secondary" onClick={() => onAnswer('other')}>{options.otherLabel}</button>
          )}
          <button className={confirmClass} onClick={() => onAnswer('confirm')}>{options.confirmLabel}</button>
        </div>
      </div>
    </div>
  )
}
