import { animate, useReducedMotion } from 'motion/react'
import { useEffect, useRef } from 'react'
import type { Overview } from '../api/types'
import { AiTeaser, type AiState } from './AiTeaser'
import { DataTable, type Column } from './DataTable'
import { Section } from './Section'
import { priorityTone } from './tones'

const PREVIEW: Column[] = [
  { key: 'incident_id', label: 'Incident' },
  { key: 'priority', label: 'Priority', badge: priorityTone },
  { key: 'state', label: 'State' },
  { key: 'service', label: 'Service' },
  { key: 'short_description', label: 'Short description', wide: true },
  { key: 'opened_by_email', label: 'Opened by' },
  { key: 'stakeholder_emails', label: 'Stakeholder emails', wide: true },
  { key: 'team_emails', label: 'Team emails', wide: true },
  { key: 'recurrence_type', label: 'Recurrence' },
  { key: 'probable_root_cause', label: 'Probable root cause', wide: true },
  { key: 'estimated_impact', label: 'Estimated impact' },
  { key: 'suggested_backlog_priority', label: 'Suggested backlog priority', wide: true },
]

function CountUp({ value }: { value: number }) {
  const element = useRef<HTMLSpanElement>(null)
  const still = useReducedMotion()
  useEffect(() => {
    if (still) return
    const run = animate(0, value, {
      duration: 0.9,
      ease: 'easeOut',
      onUpdate: (now) => {
        if (element.current) element.current.textContent = Math.round(now).toLocaleString('en')
      },
    })
    return () => {
      run.stop()
      if (element.current) element.current.textContent = value.toLocaleString('en')
    }
  }, [value, still])
  return (
    <>
      <span ref={element} aria-hidden="true">
        {value.toLocaleString('en')}
      </span>
      <span className="sr-only">{value.toLocaleString('en')}</span>
    </>
  )
}

export function OverviewSection({
  data,
  aiState,
  onGoToAi,
}: {
  data: Overview
  aiState: AiState
  onGoToAi: () => void
}) {
  const { metrics, signal } = data
  const figures: [string, number][] = [
    ['Total incidents', metrics.total],
    ['Open / in progress', metrics.open_incidents],
    ['Critical / high', metrics.critical_high],
    ['Reopened count', metrics.reopened],
    ['Recurring issues', metrics.recurring],
    ['P1 candidates', metrics.p1_candidates],
  ]
  const present = PREVIEW.filter((column) => data.preview[0] && column.key in data.preview[0])
  return (
    <Section id="overview" title="Operational overview" tone="sky" arriving>
      <dl className="grid grid-cols-2 gap-x-6 gap-y-10 sm:grid-cols-3 xl:grid-cols-6">
        {figures.map(([label, value]) => (
          <div key={label} className="flex flex-col-reverse justify-end">
            <dt className="mt-1 text-lg leading-tight font-semibold">{label}</dt>
            <dd className="figure">
              <CountUp value={value} />
            </dd>
          </div>
        ))}
      </dl>

      <AiTeaser state={aiState} onGo={onGoToAi} />

      <div className="signal">
        <h3 className="heading-3">Initial rule-based signal</h3>
        <div className="mt-4 grid gap-x-12 gap-y-6 lg:grid-cols-[1.5fr_1fr]">
          <div>
            <p className="font-bold">Main recommendation</p>
            <p className="mt-1 max-w-[62ch] text-xl leading-snug text-pretty sm:text-2xl">
              {signal.main_recommendation}
            </p>
          </div>
          <dl className="grid content-start gap-4 sm:grid-cols-2 lg:grid-cols-1">
            <div>
              <dt className="font-bold">Most impacted service</dt>
              <dd className="text-xl leading-snug">{signal.top_service}</dd>
            </div>
            <div>
              <dt className="font-bold">Most frequent probable root cause</dt>
              <dd className="text-xl leading-snug">{signal.top_root_cause}</dd>
            </div>
          </dl>
        </div>
      </div>

      <h3 className="heading-3 mt-16 mb-5">File preview</h3>
      <DataTable
        label="File preview"
        fileName="enriched-incidents.csv"
        columns={present}
        rows={data.preview}
        total={metrics.total}
      />
    </Section>
  )
}
