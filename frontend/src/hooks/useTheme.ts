import { useState } from 'react'
import { flushSync } from 'react-dom'

// Same key as the first version of the app, so returning visitors keep their choice.
const KEY = 'aisi-theme'
export type Theme = 'light' | 'dark'

/** Light unless this browser chose dark before. The change opens like a beam from the button. */
export function useTheme() {
  const [theme, setTheme] = useState<Theme>(() =>
    document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light',
  )

  function apply(next: Theme) {
    setTheme(next)
    document.documentElement.dataset.theme = next
    try {
      localStorage.setItem(KEY, next)
    } catch {
      // Storage can be blocked: the theme still works for this visit.
    }
  }

  function toggle(from: HTMLElement) {
    const next = theme === 'dark' ? 'light' : 'dark'
    const still = matchMedia('(prefers-reduced-motion: reduce)').matches
    if (still || !document.startViewTransition) return apply(next)
    const box = from.getBoundingClientRect()
    const root = document.documentElement.style
    root.setProperty('--beam-x', `${box.left + box.width / 2}px`)
    root.setProperty('--beam-y', `${box.top + box.height / 2}px`)
    document.startViewTransition(() => flushSync(() => apply(next)))
  }

  return { theme, toggle }
}
