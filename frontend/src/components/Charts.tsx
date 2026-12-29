import { motion, type Variants } from 'motion/react'
import { useState, type ReactNode } from 'react'
import type { Count } from '../api/types'
import { priorityTone } from './tones'

const GROW = { type: 'spring', bounce: 0.18, duration: 0.9 } as const

/** Marks grow when their chart scrolls into view. An empty mark cannot be observed itself. */
function grow(property: 'height' | 'width', percent: number, index: number): Variants {
  const transition = { ...GROW, delay: index * 0.07 }
  const size = `${percent}%`
  return property === 'height'
    ? { hidden: { height: 0 }, shown: { height: size, transition } }
    : { hidden: { width: 0 }, shown: { width: size, transition } }
}

const SERIES = 7

function Chart({ title, note, children }: { title: string; note?: string; children: ReactNode }) {
  return (
    <motion.figure
      className="chart"
      initial="hidden"
      whileInView="shown"
      viewport={{ once: true, amount: 0.3 }}
    >
      <figcaption>
        <span className="block font-display text-3xl leading-none font-extrabold">{title}</span>
        {note && <span className="mt-1 block">{note}</span>}
      </figcaption>
      {children}
    </motion.figure>
  )
}

/** Values are written next to every mark, so the chart reads without colour or hover. */
export function PriorityColumns({ data }: { data: Count[] }) {
  const top = Math.max(...data.map((item) => item.count))
  return (
    <Chart title="Incidents by priority">
      <ul className="mt-6 flex h-72 items-end gap-4 border-b-2 border-ink">
        {data.map((item, index) => (
          <li key={item.label} className="flex h-full min-w-0 flex-1 flex-col justify-end">
            <span className="text-center font-display text-4xl leading-none font-extrabold">
              {item.count}
            </span>
            <motion.span
              aria-hidden="true"
              className={`mark mx-auto mt-1.5 w-full max-w-20 rounded-t-md dot-${priorityTone(item.label)}`}
              variants={grow('height', (item.count / top) * 72, index)}
            />
            <span className="order-first -mb-1 truncate text-center font-semibold">
              {item.label}
            </span>
          </li>
        ))}
      </ul>
    </Chart>
  )
}

export function RankedBars({
  title,
  data,
  tone,
}: {
  title: string
  data: Count[]
  tone: 'cobalt' | 'orange'
}) {
  const top = Math.max(...data.map((item) => item.count))
  const total = data.reduce((sum, item) => sum + item.count, 0)
  return (
    <Chart title={title}>
      <ul className="mt-5 grid gap-4">
        {data.map((item, index) => (
          <li key={item.label} title={`${Math.round((item.count / total) * 100)}% of incidents`}>
            <span className="flex justify-between gap-4 leading-snug">
              <span className="font-semibold">{item.label}</span>
              <span className="font-bold tabular-nums">{item.count}</span>
            </span>
            <motion.span
              aria-hidden="true"
              className={`mark mt-1 block h-4 rounded-r-md ${tone === 'cobalt' ? 'bg-series-1' : 'bg-series-2'}`}
              variants={grow('width', (item.count / top) * 100, index)}
            />
          </li>
        ))}
      </ul>
    </Chart>
  )
}

const RADIUS = 74
const LENGTH = 2 * Math.PI * RADIUS

export function ServiceDonut({ data }: { data: Count[] }) {
  const [active, setActive] = useState<number | null>(null)
  const total = data.reduce((sum, item) => sum + item.count, 0)
  const rest = data.slice(SERIES)
  const slices =
    rest.length > 1
      ? [
          ...data.slice(0, SERIES),
          {
            label: `${rest.length} other services`,
            count: rest.reduce((sum, item) => sum + item.count, 0),
          },
        ]
      : data
  let start = 0
  return (
    <Chart title="Incident volume by service">
      <div className="mt-5 flex flex-wrap items-center gap-x-8 gap-y-5">
        <div className="relative mx-auto size-56 shrink-0">
          <svg viewBox="0 0 200 200" className="size-full -rotate-90" aria-hidden="true">
            {slices.map((slice, index) => {
              const length = (slice.count / total) * LENGTH
              const gap = slices.length > 1 ? 2.5 : 0
              const offset = -start
              start += length
              return (
                <motion.circle
                  key={slice.label}
                  cx="100"
                  cy="100"
                  r={RADIUS}
                  fill="none"
                  stroke={`var(--series-${index + 1})`}
                  strokeWidth={active === index ? 44 : 36}
                  strokeDashoffset={offset}
                  opacity={active === null || active === index ? 1 : 0.35}
                  className="transition-[stroke-width,opacity] duration-200"
                  variants={{
                    hidden: { strokeDasharray: `0 ${LENGTH}` },
                    shown: {
                      strokeDasharray: `${Math.max(length - gap, 1)} ${LENGTH}`,
                      transition: { duration: 0.7, ease: 'easeOut', delay: index * 0.05 },
                    },
                  }}
                  onPointerEnter={() => setActive(index)}
                  onPointerLeave={() => setActive(null)}
                />
              )
            })}
          </svg>
          <p
            aria-hidden="true"
            className="pointer-events-none absolute inset-0 grid place-content-center text-center leading-none"
          >
            <span className="font-display text-6xl font-extrabold">
              {active === null ? total : slices[active]?.count}
            </span>
            <span className="font-semibold">incidents</span>
          </p>
        </div>
        <ul className="grid min-w-[min(15rem,100%)] flex-1 gap-1">
          {slices.map((slice, index) => (
            <li
              key={slice.label}
              className={`flex items-center gap-2.5 rounded-lg px-2 py-0.5 ${active === index ? 'bg-hover' : ''}`}
              onPointerEnter={() => setActive(index)}
              onPointerLeave={() => setActive(null)}
            >
              <span
                aria-hidden="true"
                className="mark size-3.5 shrink-0 rounded-sm"
                style={{ background: `var(--series-${index + 1})` }}
              />
              <span className="min-w-0 flex-1 leading-snug">{slice.label}</span>
              <span className="font-bold tabular-nums">{slice.count}</span>
              <span className="w-11 text-right tabular-nums">
                {Math.round((slice.count / total) * 100)}%
              </span>
            </li>
          ))}
        </ul>
      </div>
    </Chart>
  )
}
