import { ArrowDown } from 'lucide-react'
import { Blip } from './Blip'

export type AiState = 'ready' | 'running' | 'done'

const COPY: Record<AiState, { title: string; text: string; action: string }> = {
  ready: {
    title: 'You have the numbers. Let AI write what comes next.',
    text: 'A decision brief, two stakeholder emails and two meeting invites, drafted from these incidents.',
    action: 'Go to AI analysis',
  },
  running: {
    title: 'Blip is on the case.',
    text: 'The AI is writing your decision brief, emails and meeting invites.',
    action: 'See the progress',
  },
  done: {
    title: 'Your drafts are ready.',
    text: 'The emails, the meeting invites and the decision brief are waiting for you.',
    action: 'Go to the drafts',
  },
}

/** Points to the AI analysis from the overview, so nobody stops at the data. */
export function AiTeaser({ state, onGo }: { state: AiState; onGo: () => void }) {
  const { title, text, action } = COPY[state]
  return (
    <aside aria-label="AI analysis" className="ai-teaser">
      <Blip mood={state === 'running' ? 'busy' : 'happy'} className="ai-teaser-blip" />
      <div className="min-w-0 flex-1">
        <h3 className="heading-3">{title}</h3>
        <p className="mt-2 max-w-[52ch] text-lg leading-snug">{text}</p>
      </div>
      <button type="button" className="button button-signal" onClick={onGo}>
        {action}
        <ArrowDown aria-hidden size={24} className="ai-teaser-arrow" />
      </button>
    </aside>
  )
}
