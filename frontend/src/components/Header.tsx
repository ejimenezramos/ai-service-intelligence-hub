import { Moon, Sun } from 'lucide-react'
import { motion } from 'motion/react'
import { useEffect, useRef } from 'react'
import { useCurrentSection } from '../hooks/useCurrentSection'
import type { Theme } from '../hooks/useTheme'

export type NavLink = { id: string; label: string }

export function Header({
  links,
  theme,
  onToggleTheme,
}: {
  links: NavLink[]
  theme: Theme
  onToggleTheme: (from: HTMLElement) => void
}) {
  const current = useCurrentSection(links.map((link) => link.id))
  const nav = useRef<HTMLElement>(null)
  const steps = links.length > 1

  // On small screens the steps scroll sideways: keep the current one in sight.
  useEffect(() => {
    const link = nav.current?.querySelector<HTMLElement>('[aria-current]')
    if (link) nav.current?.scrollTo({ left: link.offsetLeft - 60, behavior: 'smooth' })
  }, [current])

  return (
    <header className="header">
      <a href="#top" className="flex min-h-11 shrink-0 items-center gap-2.5 rounded-xl pr-2 pl-1">
        <img src="/favicon.svg" alt="" className="size-9 shrink-0" />
        <span
          className={`font-display text-xl leading-none font-extrabold whitespace-nowrap ${steps ? 'max-[1099px]:sr-only' : ''}`}
        >
          AI Service Intelligence Hub
        </span>
      </a>
      {steps && (
        <nav ref={nav} aria-label="Workflow" className="header-nav">
          {links.map((link) => (
            <a
              key={link.id}
              href={`#${link.id}`}
              aria-current={current === link.id ? 'location' : undefined}
              className="relative flex min-h-11 items-center rounded-xl px-3 font-semibold whitespace-nowrap"
            >
              {current === link.id && (
                <motion.span
                  layoutId="nav-mark"
                  className="absolute inset-x-0 inset-y-1 rounded-xl bg-signal"
                  transition={{ type: 'spring', bounce: 0.2, duration: 0.5 }}
                />
              )}
              <span className={`relative ${current === link.id ? 'text-on-signal' : ''}`}>
                {link.label}
              </span>
            </a>
          ))}
        </nav>
      )}
      <button
        type="button"
        className="theme-toggle"
        aria-label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
        onClick={(event) => onToggleTheme(event.currentTarget)}
      >
        <motion.span
          key={theme}
          initial={{ rotate: -90, scale: 0.4 }}
          animate={{ rotate: 0, scale: 1 }}
          transition={{ type: 'spring', bounce: 0.45, duration: 0.6 }}
        >
          {theme === 'dark' ? <Sun aria-hidden size={22} /> : <Moon aria-hidden size={22} />}
        </motion.span>
      </button>
    </header>
  )
}
