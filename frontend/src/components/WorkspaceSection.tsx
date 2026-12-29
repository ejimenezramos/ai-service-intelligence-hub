import { ListChecks, MessagesSquare, UsersRound } from 'lucide-react'
import { AnimatePresence, motion } from 'motion/react'
import { useState, type KeyboardEvent, type ReactNode } from 'react'
import type { Overview } from '../api/types'
import { PriorityColumns, RankedBars, ServiceDonut } from './Charts'
import { DataTable, type Column } from './DataTable'
import { Section } from './Section'
import { impactTone, priorityTone, signalTone } from './tones'

const PATTERNS: Column[] = [
  {
    key: 'pattern_signal',
    label: 'Signal',
    help: 'Fast visual indicator based on incident concentration.',
    badge: signalTone,
  },
  { key: 'service', label: 'Service' },
  { key: 'probable_root_cause', label: 'Probable root cause', wide: true },
  { key: 'recurrence_type', label: 'Recurrence' },
  { key: 'incident_count', label: 'Incidents' },
]

const BACKLOG: Column[] = [
  { key: 'incident_id', label: 'Incident' },
  { key: 'service', label: 'Service' },
  { key: 'short_description', label: 'Short description', wide: true },
  {
    key: 'priority_signal',
    label: 'Priority',
    help: 'Visual priority signal for quick scanning.',
    badge: priorityTone,
  },
  {
    key: 'impact_signal',
    label: 'Estimated impact',
    help: 'Impact badge generated from priority, recurrence and business impact signals.',
    badge: impactTone,
  },
  { key: 'estimated_effort', label: 'Effort' },
  { key: 'value_score', label: 'Value score' },
  { key: 'effort_score', label: 'Effort score' },
  { key: 'value_effort_ratio', label: 'Value / effort', decimals: 2 },
  { key: 'suggested_backlog_priority', label: 'Suggested backlog priority', wide: true },
  { key: 'recommended_action', label: 'Recommended action', wide: true },
]

const SUPPORT = [
  {
    icon: UsersRound,
    title: 'Team coordination',
    text: 'Identify workload concentration, recurring services and ownership signals to guide follow-up conversations with the right teams.',
  },
  {
    icon: ListChecks,
    title: 'Backlog refinement',
    text: 'Translate incidents into backlog candidates using impact, effort, recurrence and value/effort ratio.',
  },
  {
    icon: MessagesSquare,
    title: 'Stakeholder communication',
    text: 'Convert technical incidents into business-readable messages, priorities and recommended next actions.',
  },
]

const TABS = ['Patterns', 'Backlog priorities', 'Visual insights', 'Leadership support'] as const
type Tab = (typeof TABS)[number]

export function WorkspaceSection({ data }: { data: Overview }) {
  const [tab, setTab] = useState<Tab>('Patterns')

  function onKey(event: KeyboardEvent<HTMLDivElement>) {
    const now = TABS.indexOf(tab)
    const next = {
      ArrowRight: (now + 1) % TABS.length,
      ArrowLeft: (now + TABS.length - 1) % TABS.length,
      Home: 0,
      End: TABS.length - 1,
    }[event.key]
    if (next === undefined) return
    event.preventDefault()
    setTab(TABS[next]!)
    ;(event.currentTarget.children[next] as HTMLElement).focus()
  }

  const { metrics, charts } = data
  const panels: Record<Tab, ReactNode> = {
    Patterns: (
      <>
        <p className="mb-5 max-w-[70ch] text-lg leading-snug">
          Patterns are generated deterministically from service, probable root cause and recurrence
          signals. This keeps the analysis explainable and auditable.
        </p>
        <DataTable
          label="Patterns"
          fileName="incident-patterns.csv"
          columns={PATTERNS}
          rows={data.patterns}
        />
      </>
    ),
    'Backlog priorities': (
      <DataTable
        label="Backlog priorities"
        fileName="backlog-priorities.csv"
        columns={BACKLOG}
        rows={data.backlog}
        total={metrics.total}
      />
    ),
    'Visual insights': (
      <>
        <div className="flex flex-wrap items-end justify-between gap-x-12 gap-y-6">
          <div className="max-w-[46ch]">
            <h3 className="heading-3">Incident intelligence cockpit</h3>
            <p className="mt-1 text-lg leading-snug">
              Executive-ready views for priority, services, root-cause concentration and backlog
              focus.
            </p>
          </div>
          <dl className="flex flex-wrap gap-x-8 gap-y-3">
            {[
              ['Critical / high', metrics.critical_high],
              ['Recurring signals', metrics.recurring],
              ['P1 candidates', metrics.p1_candidates],
            ].map(([label, value]) => (
              <div key={label} className="flex items-baseline gap-2">
                <dt className="order-last font-semibold">{label}</dt>
                <dd className="font-display text-5xl leading-none font-extrabold">{value}</dd>
              </div>
            ))}
          </dl>
        </div>
        <div className="mt-8 grid gap-6 lg:grid-cols-2">
          <PriorityColumns data={charts.priority} />
          <ServiceDonut data={charts.service} />
          <RankedBars
            title="Probable root cause distribution"
            data={charts.root_cause}
            tone="cobalt"
          />
          <RankedBars
            title="Suggested backlog priority"
            data={charts.backlog_priority}
            tone="orange"
          />
        </div>
      </>
    ),
    'Leadership support': (
      <ul className="grid gap-x-10 gap-y-10 md:grid-cols-3">
        {SUPPORT.map(({ icon: Icon, title, text }) => (
          <li key={title}>
            <Icon aria-hidden size={56} strokeWidth={1.75} className="text-cobalt" />
            <h3 className="heading-3 mt-4">{title}</h3>
            <p className="mt-2 text-lg leading-snug">{text}</p>
          </li>
        ))}
      </ul>
    ),
  }

  return (
    <Section id="workspace" title="Incident workspace" tone="plain">
      <div role="tablist" aria-label="Incident workspace" className="tabs" onKeyDown={onKey}>
        {TABS.map((name, index) => (
          <button
            key={name}
            type="button"
            role="tab"
            id={`tab-${index}`}
            aria-selected={tab === name}
            aria-controls="workspace-panel"
            tabIndex={tab === name ? 0 : -1}
            onClick={() => setTab(name)}
          >
            {tab === name && (
              <motion.span
                layoutId="tab-mark"
                className="absolute inset-0 rounded-2xl bg-ink"
                transition={{ type: 'spring', bounce: 0.18, duration: 0.5 }}
              />
            )}
            <span className="relative">{name}</span>
          </button>
        ))}
      </div>
      <div
        role="tabpanel"
        id="workspace-panel"
        aria-labelledby={`tab-${TABS.indexOf(tab)}`}
        className="mt-8"
      >
        <AnimatePresence mode="wait" initial={false}>
          <motion.div
            key={tab}
            initial={{ opacity: 0, x: 24 }}
            animate={{ opacity: 1, x: 0 }}
            exit={{ opacity: 0, x: -24 }}
            transition={{ duration: 0.18 }}
          >
            {panels[tab]}
          </motion.div>
        </AnimatePresence>
      </div>
    </Section>
  )
}
