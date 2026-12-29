import { ArrowDown } from 'lucide-react'
import { motion, useReducedMotion } from 'motion/react'
import { useEffect, useRef } from 'react'
import { Blip } from './Blip'

// Where each loose ticket starts, and where it lands on the pile.
const TICKETS = [
  { text: 'Checkout timeout', tone: 'critical', from: [-420, -250, -24], to: [6, 0, -3] },
  { text: 'Login loop', tone: 'high', from: [330, -330, 18], to: [-8, -30, 2] },
  { text: 'Payment latency', tone: 'critical', from: [-560, -40, 14], to: [10, -60, -1] },
  { text: 'CRM sync failed', tone: 'medium', from: [380, 60, -20], to: [-4, -90, 3] },
  { text: 'Stock not updated', tone: 'low', from: [-180, -420, 30], to: [4, -120, -2] },
] as const

export function Hero() {
  const blip = useRef<SVGSVGElement>(null)
  const still = useReducedMotion()

  // Blip looks at the pointer.
  useEffect(() => {
    if (still) return
    const look = (event: PointerEvent) => {
      const box = blip.current?.getBoundingClientRect()
      if (!box) return
      const x = event.clientX - (box.left + box.width / 2)
      const y = event.clientY - (box.top + box.height / 2)
      const distance = Math.hypot(x, y) || 1
      const reach = Math.min(8, distance / 40)
      blip.current?.style.setProperty('--look-x', `${(x / distance) * reach}px`)
      blip.current?.style.setProperty('--look-y', `${(y / distance) * reach}px`)
    }
    addEventListener('pointermove', look, { passive: true })
    return () => removeEventListener('pointermove', look)
  }, [still])

  return (
    <section className="hero" aria-labelledby="hero-title">
      <h1 id="hero-title" className="hero-title">
        <span>Unify incidents. </span>
        <span>Simplify leadership </span>
        <span>decisions.</span>
      </h1>
      <div className="hero-copy">
        <p className="max-w-[34rem] text-xl leading-snug font-medium text-pretty">
          Turn ServiceNow-like exports into measurable operational signals, stakeholder-ready
          communication, backlog focus and executive-grade AI recommendations.
        </p>
        <a href="#input" className="button button-primary mt-7">
          Analyze incidents
          <ArrowDown aria-hidden size={22} />
        </a>
      </div>
      <div className="hero-stage" aria-hidden="true">
        <Blip ref={blip} mood="happy" className="hero-blip" />
        <div className="hero-pile">
          {TICKETS.map(({ text, tone, from, to }, index) => (
            <motion.div
              key={text}
              className="ticket"
              initial={still ? false : { x: from[0], y: from[1], rotate: from[2], opacity: 0 }}
              animate={{ x: to[0], y: to[1], rotate: to[2], opacity: 1 }}
              transition={{
                type: 'spring',
                bounce: 0.28,
                duration: 1.1,
                delay: 0.25 + index * 0.16,
                opacity: { duration: 0.2, delay: 0.1 + index * 0.1 },
              }}
            >
              <span className={`dot dot-${tone}`} />
              {text}
            </motion.div>
          ))}
        </div>
      </div>
    </section>
  )
}
