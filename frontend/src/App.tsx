import { MotionConfig } from 'motion/react'
import { useEffect, useRef, useState } from 'react'
import { ApiError, getInsights, getOverview } from './api/client'
import type { Insights, Overview, Progress } from './api/types'
import { AiSection } from './components/AiSection'
import { BriefSection } from './components/BriefSection'
import { CommunicationsSection } from './components/CommunicationsSection'
import { Footer } from './components/Footer'
import { Header, type NavLink } from './components/Header'
import { Hero } from './components/Hero'
import { InputSection } from './components/InputSection'
import { OverviewSection } from './components/OverviewSection'
import { WorkspaceSection } from './components/WorkspaceSection'
import { useTheme } from './hooks/useTheme'

const asApiError = (error: unknown) =>
  error instanceof ApiError ? error : new ApiError('internal_error')

/** Take the reader, and the keyboard, to a section that has just appeared. */
function goTo(id: string) {
  document.getElementById(`${id}-title`)?.focus({ preventScroll: true })
  // offsetTop ignores the entrance animation, which would throw scrollIntoView off.
  const section = document.getElementById(id)
  if (section) window.scrollTo({ top: section.offsetTop - 24 })
}

/** Take the reader to the button that starts the AI analysis, and make it wave. */
function goToGenerate() {
  goTo('ai-analysis')
  const button = document.getElementById('generate-insights')
  if (!button) return
  button.focus({ preventScroll: true })
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) return
  button.animate(
    { transform: ['none', 'scale(1.1) rotate(-2deg)', 'scale(1.1) rotate(2deg)', 'none'] },
    { duration: 450, delay: 700, iterations: 2, easing: 'ease-in-out' },
  )
}

export default function App() {
  const { theme, toggle } = useTheme()

  const [file, setFile] = useState<File | null>(null)
  const [overview, setOverview] = useState<Overview | null>(null)
  const [reading, setReading] = useState(false)
  const [fileError, setFileError] = useState<ApiError | null>(null)

  const [insights, setInsights] = useState<Insights | null>(null)
  const [running, setRunning] = useState(false)
  const [progress, setProgress] = useState<Progress | null>(null)
  const [aiError, setAiError] = useState<ApiError | null>(null)

  const upload = useRef<AbortController | null>(null)
  const analysis = useRef<AbortController | null>(null)

  async function openFile(next: File) {
    // A new file starts over: results of the previous one would mislead.
    upload.current?.abort()
    analysis.current?.abort()
    const control = new AbortController()
    upload.current = control
    setFile(next)
    setOverview(null)
    setInsights(null)
    setRunning(false)
    setFileError(null)
    setAiError(null)
    setReading(true)
    try {
      setOverview(await getOverview(next, control.signal))
    } catch (error) {
      if (!control.signal.aborted) setFileError(asApiError(error))
    } finally {
      if (!control.signal.aborted) setReading(false)
    }
  }

  async function generate() {
    if (!file || running) return
    const control = new AbortController()
    analysis.current = control
    setInsights(null)
    setAiError(null)
    setProgress(null)
    setRunning(true)
    goTo('ai-analysis')
    try {
      setInsights(await getInsights(file, control.signal, setProgress))
    } catch (error) {
      if (!control.signal.aborted) setAiError(asApiError(error))
    } finally {
      if (!control.signal.aborted) setRunning(false)
    }
  }

  useEffect(() => {
    if (overview) goTo('overview')
  }, [overview])
  useEffect(() => {
    if (insights) goTo('communications')
  }, [insights])

  const links: NavLink[] = [
    { id: 'input', label: 'Input' },
    ...(overview
      ? [
          { id: 'overview', label: 'Overview' },
          { id: 'workspace', label: 'Workspace' },
          { id: 'ai-analysis', label: 'AI analysis' },
        ]
      : []),
    ...(insights
      ? [
          { id: 'communications', label: 'Communications' },
          { id: 'brief', label: 'Decision brief' },
        ]
      : []),
  ]

  return (
    <MotionConfig reducedMotion="user">
      <a href="#input" className="skip-link">
        Skip to the incident upload
      </a>
      <div id="top" />
      <Header links={links} theme={theme} onToggleTheme={toggle} />
      <main>
        <Hero />
        <InputSection
          file={file}
          loading={reading}
          error={fileError}
          onFile={openFile}
          onDemoError={setFileError}
        />
        {overview && (
          <>
            <OverviewSection
              data={overview}
              aiState={running ? 'running' : insights ? 'done' : 'ready'}
              onGoToAi={insights ? () => goTo('communications') : goToGenerate}
            />
            <WorkspaceSection data={overview} />
            <AiSection
              running={running}
              progress={progress}
              error={aiError}
              done={insights !== null}
              onGenerate={generate}
            />
          </>
        )}
        {insights && (
          <>
            <CommunicationsSection insights={insights} onRetry={generate} />
            <BriefSection insights={insights} />
          </>
        )}
      </main>
      <Footer />
    </MotionConfig>
  )
}
