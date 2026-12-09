// Open/close state for a dropdown menu. A click anywhere outside the menu closes it.

import { useEffect, useRef, useState } from 'react'

export function useMenu() {
  const [open, setOpen] = useState(false)
  const ref = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (!open) {
      return
    }
    function onMouseDown(event: MouseEvent) {
      const anchor = ref.current
      if (anchor !== null && !anchor.contains(event.target as Node)) {
        setOpen(false)
      }
    }
    window.addEventListener('mousedown', onMouseDown)
    return () => window.removeEventListener('mousedown', onMouseDown)
  }, [open])

  return { open: open, setOpen: setOpen, ref: ref }
}
