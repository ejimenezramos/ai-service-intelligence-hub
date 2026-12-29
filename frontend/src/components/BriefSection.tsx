import type { Insights } from '../api/types'
import { Section } from './Section'

export function BriefSection({ insights }: { insights: Insights }) {
  const { decision } = insights
  const lists: [string, string[]][] = [
    ['Key patterns', decision.key_patterns],
    ['Backlog priorities', decision.backlog_priorities],
    ['Probable root causes', decision.probable_root_causes],
    ['Leadership actions', decision.leadership_actions],
  ]
  return (
    <Section id="brief" title={insights.brief_title} tone="butter">
      <h3 className="text-lg font-bold">Executive summary</h3>
      <p className="mt-1 max-w-[56ch] text-2xl leading-snug font-medium text-pretty sm:text-3xl">
        {decision.executive_summary}
      </p>
      <div className="mt-14 grid gap-x-12 gap-y-12 md:grid-cols-2">
        {lists.map(([title, items]) => (
          <div key={title} className="border-t-4 border-ink pt-4">
            <h3 className="heading-3">{title}</h3>
            {items.length > 0 ? (
              <ul className="brief-list">
                {items.map((item, index) => (
                  <li key={index}>{item}</li>
                ))}
              </ul>
            ) : (
              <p className="mt-3 text-lg">No data returned.</p>
            )}
          </div>
        ))}
      </div>
      <figure className="mt-14 border-t-4 border-ink pt-4">
        <figcaption className="heading-3">Stakeholder message</figcaption>
        <blockquote className="mt-3 max-w-[60ch] text-2xl leading-snug text-pretty">
          {decision.stakeholder_message}
        </blockquote>
      </figure>
    </Section>
  )
}
