import type { ReactNode } from 'react'

export type Tone = 'plain' | 'sky' | 'cobalt' | 'rose' | 'butter'

/** One sheet of the page. Sheets overlap like folders on a desk. */
export function Section({
  id,
  title,
  tone,
  arriving = false,
  children,
}: {
  id: string
  title: string
  tone: Tone
  /** True when the sheet appears after a user action. */
  arriving?: boolean
  children: ReactNode
}) {
  return (
    <section
      id={id}
      aria-labelledby={`${id}-title`}
      className={`sheet sheet-${tone} ${arriving ? 'sheet-arriving' : ''}`}
    >
      <div className="sheet-inner">
        <h2 id={`${id}-title`} tabIndex={-1} className="heading-2">
          {title}
        </h2>
        {children}
      </div>
    </section>
  )
}
