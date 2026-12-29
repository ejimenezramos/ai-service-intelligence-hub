import { Sparkles } from 'lucide-react'
import { AnimatePresence, motion } from 'motion/react'
import { useEffect, useState } from 'react'
import type { ApiError } from '../api/client'
import type { Progress } from '../api/types'
import { aiErrorMessage, progressMessage, WAITING_LINES } from '../copy/messages'
import { Blip } from './Blip'
import { Notice } from './Notice'
import { Section } from './Section'

function Waiting({ progress }: { progress: Progress | null }) {
  const [seconds, setSeconds] = useState(0)
  useEffect(() => {
    const timer = setInterval(() => setSeconds((now) => now + 1), 1000)
    return () => clearInterval(timer)
  }, [])
  const line = WAITING_LINES[Math.floor(seconds / 4) % WAITING_LINES.length]!
  return (
    <div className="mt-8">
      <p role="status" className="font-display text-4xl leading-none font-extrabold text-balance">
        {progressMessage(progress)}
      </p>
      <div aria-hidden="true" className="mt-3 h-8 overflow-hidden text-xl">
        <AnimatePresence mode="wait">
          <motion.p
            key={line}
            initial={{ y: 24, opacity: 0 }}
            animate={{ y: 0, opacity: 1 }}
            exit={{ y: -24, opacity: 0 }}
            transition={{ duration: 0.25 }}
            className="truncate"
          >
            {line}
          </motion.p>
        </AnimatePresence>
      </div>
      <p className="mt-1 text-lg">
        AI providers are reviewing impact, recurrence, root-cause signals, stakeholder ownership and
        leadership actions. This usually takes less than a minute ({seconds} s).
      </p>
    </div>
  )
}

export function AiSection({
  running,
  progress,
  error,
  done,
  onGenerate,
}: {
  running: boolean
  progress: Progress | null
  error: ApiError | null
  done: boolean
  onGenerate: () => void
}) {
  return (
    <Section id="ai-analysis" title="AI analysis" tone="cobalt">
      <div className="grid items-center gap-x-12 gap-y-10 lg:grid-cols-[1.4fr_1fr]">
        <div>
          <h3 className="heading-3">Generate leadership-ready analysis</h3>
          <p className="mt-2 max-w-[58ch] text-xl leading-snug">
            The AI engine reviews enriched incident data and produces communication drafts, call
            suggestions, root-cause signals, backlog priorities and leadership actions.
          </p>
          {running ? (
            <Waiting progress={progress} />
          ) : (
            <button
              id="generate-insights"
              type="button"
              className="button button-signal mt-8"
              onClick={onGenerate}
            >
              <Sparkles aria-hidden size={24} />
              {done ? 'Generate again' : 'Generate insights'}
            </button>
          )}
        </div>
        <Blip
          mood={running ? 'busy' : error ? 'oops' : done ? 'happy' : 'idle'}
          className="mx-auto w-64 sm:w-80"
        />
      </div>
      {error && !running && (
        <div className="mt-10">
          <Notice message={aiErrorMessage(error)} mood={null} role="alert" />
        </div>
      )}
    </Section>
  )
}
