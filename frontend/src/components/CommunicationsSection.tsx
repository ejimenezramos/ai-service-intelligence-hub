import { ArrowRight, CalendarDays, CalendarPlus, Mail, RotateCcw, Send } from 'lucide-react'
import type { Call, Email, Insights } from '../api/types'
import { failureLine, sourceMessage } from '../copy/messages'
import { Notice } from './Notice'
import { Section } from './Section'

const external = { target: '_blank', rel: 'noopener noreferrer' }

/** Outlook cuts long links, so the complete event also goes in a calendar file. */
function openOutlook(call: Call) {
  const tab = window.open('about:blank', '_blank') // must open inside the click
  const link = document.createElement('a')
  link.href = call.ics_link
  link.download = call.ics_filename
  document.body.append(link)
  link.click()
  link.remove()
  setTimeout(() => {
    if (tab && !tab.closed) tab.location.href = call.outlook_calendar_link
    else window.location.href = call.outlook_calendar_link
  }, 450)
}

function EmailCard({ email }: { email: Email }) {
  return (
    <article className="draft">
      <p className="flex items-center gap-2 font-semibold">
        <Mail aria-hidden size={20} /> Email for {email.audience}
      </p>
      <h4 className="mt-3 font-display text-3xl leading-none font-extrabold break-words">
        {email.subject}
      </h4>
      <dl className="mt-4 grid gap-3">
        <div>
          <dt className="font-bold">Stakeholders / teams</dt>
          <dd className="leading-snug">{email.stakeholder_summary}</dd>
        </div>
        <div>
          <dt className="font-bold">Impact</dt>
          <dd className="leading-snug">{email.impact_summary}</dd>
        </div>
      </dl>
      <details className="draft-body">
        <summary>Read the draft</summary>
        <p className="mt-2 leading-snug break-words whitespace-pre-wrap">{email.content}</p>
      </details>
      <div className="mt-auto flex flex-wrap gap-2 pt-5">
        <a className="button button-small" href={email.gmail_link} {...external}>
          <Send aria-hidden size={18} /> Gmail
        </a>
        <a className="button button-small" href={email.outlook_link} {...external}>
          <Send aria-hidden size={18} /> Outlook
        </a>
        <a className="button button-small min-[900px]:hidden" href={email.mailto_link}>
          <Mail aria-hidden size={18} /> Mail app
        </a>
      </div>
    </article>
  )
}

function CallCard({ call }: { call: Call }) {
  return (
    <article className="draft">
      <p className="flex items-center gap-2 font-semibold">
        <CalendarDays aria-hidden size={20} /> Call suggestion
      </p>
      <h4 className="mt-3 font-display text-3xl leading-none font-extrabold break-words">
        {call.title}
      </h4>
      <dl className="mt-4 grid gap-3">
        <div>
          <dt className="font-bold">Stakeholders / teams</dt>
          <dd className="leading-snug">{call.stakeholder_summary}</dd>
        </div>
        <div>
          <dt className="font-bold">Purpose</dt>
          <dd className="leading-snug">{call.purpose}</dd>
        </div>
      </dl>
      <div className="mt-auto flex flex-wrap gap-2 pt-5">
        <a className="button button-small" href={call.calendar_link} {...external}>
          <CalendarPlus aria-hidden size={18} /> Google Calendar
        </a>
        <button
          type="button"
          className="button button-small"
          title="Downloads the complete event and opens Outlook Calendar"
          onClick={() => openOutlook(call)}
        >
          <CalendarPlus aria-hidden size={18} /> Outlook / Teams
        </button>
      </div>
    </article>
  )
}

export function CommunicationsSection({
  insights,
  onRetry,
}: {
  insights: Insights
  onRetry: () => void
}) {
  const message = sourceMessage(insights)
  return (
    <Section id="communications" title="Communication assistant" tone="rose" arriving>
      {message && (
        <div className="mb-10">
          <Notice
            message={message}
            role="status"
            mood={insights.source === 'hugging_face' ? 'happy' : 'oops'}
          >
            <ul className="mt-3">
              {insights.failures.map((failure) => (
                <li key={failure.provider}>{failureLine(failure)}.</li>
              ))}
            </ul>
            {insights.source === 'backend_fallback' && (
              <button type="button" className="button button-quiet mt-5" onClick={onRetry}>
                <RotateCcw aria-hidden size={20} />
                Try the AI again
              </button>
            )}
          </Notice>
        </div>
      )}
      <a href="#brief" className="link mb-8 text-lg">
        Go to the {insights.brief_title}
        <ArrowRight aria-hidden size={20} />
      </a>
      <div className="grid gap-6 md:grid-cols-2">
        {insights.emails.map((email, index) => (
          <EmailCard key={index} email={email} />
        ))}
        {insights.calls.map((call, index) => (
          <CallCard key={index} call={call} />
        ))}
      </div>
    </Section>
  )
}
