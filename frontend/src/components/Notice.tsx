import { motion } from 'motion/react'
import { useEffect, useRef, type ReactNode } from 'react'
import type { Message } from '../copy/messages'
import { Blip, type Mood } from './Blip'

/** A problem, or news about a backup provider, told by Blip. */
export function Notice({
  message,
  mood = 'oops',
  role,
  children,
}: {
  message: Message
  /** Null when a Blip next to the notice already reacts. */
  mood?: Mood | null
  role: 'alert' | 'status'
  children?: ReactNode
}) {
  const box = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (role === 'alert') box.current?.scrollIntoView?.({ block: 'nearest' })
  }, [role, message.title])
  return (
    <motion.div
      ref={box}
      role={role}
      className="notice"
      initial={{ opacity: 0, scale: 0.94 }}
      animate={{ opacity: 1, scale: 1 }}
      transition={{ type: 'spring', bounce: 0.35, duration: 0.5 }}
    >
      {mood && <Blip mood={mood} className="w-24 shrink-0 self-start sm:w-36" />}
      <div className="min-w-0 flex-1">
        <p className="font-display text-3xl leading-[0.95] font-extrabold text-balance sm:text-4xl">
          {message.title}
        </p>
        <p className="mt-2 max-w-[60ch] text-lg leading-snug">{message.body}</p>
        {children}
      </div>
    </motion.div>
  )
}
