// A short message at the bottom of the window that hides itself.
//   success: something worked      note: worth knowing, not an error      error: something failed

import { useRef, useState } from 'react'
import { AlertTriangle, Check, Info } from 'lucide-react'

export type ToastKind = 'success' | 'note' | 'error'

type ToastMessage = {
  text: string
  kind: ToastKind
}

export function useToast() {
  const [message, setMessage] = useState<ToastMessage | null>(null)
  const timer = useRef<number | undefined>(undefined)

  function showToast(text: string, kind: ToastKind = 'success') {
    setMessage({ text: text, kind: kind })
    window.clearTimeout(timer.current)
    let duration = 2600
    if (kind !== 'success') {
      duration = 7000 // longer messages, more time to read them
    }
    timer.current = window.setTimeout(() => setMessage(null), duration)
  }

  let toast = null
  if (message !== null) {
    let icon = <Check size={12} strokeWidth={3} />
    if (message.kind === 'note') {
      icon = <Info size={12} strokeWidth={3} />
    }
    if (message.kind === 'error') {
      icon = <AlertTriangle size={12} strokeWidth={3} />
    }
    toast = (
      <div className={'toast glass ' + message.kind} role="status">
        <span className="icon">{icon}</span>
        <span>{message.text}</span>
      </div>
    )
  }
  return { showToast: showToast, toast: toast }
}
