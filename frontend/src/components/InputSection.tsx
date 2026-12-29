import { Download, FileSpreadsheet, FolderOpen, RotateCcw } from 'lucide-react'
import { useEffect, useRef, useState, type DragEvent } from 'react'
import { demoUrl, getDemoFile, getDemos, type ApiError } from '../api/client'
import type { Demo } from '../api/types'
import { uploadMessage } from '../copy/messages'
import { Blip } from './Blip'
import { Notice } from './Notice'
import { Section } from './Section'

const GUIDANCE = [
  {
    title: 'Accepted files',
    text: 'CSV, XLSX or XLS exported from ServiceNow or another ITSM tool.',
  },
  {
    title: 'Recommended columns',
    text: 'incident_id, priority, state, service, category, opened_at, closed_at and assignment_group.',
  },
  {
    title: 'Better AI output',
    text: 'Add business_impact, short_description, description, reopened_count and stakeholder/team emails.',
  },
]

export function InputSection({
  file,
  loading,
  error,
  onFile,
  onDemoError,
}: {
  file: File | null
  loading: boolean
  error: ApiError | null
  onFile: (file: File) => void
  onDemoError: (error: ApiError) => void
}) {
  const input = useRef<HTMLInputElement>(null)
  const [dragging, setDragging] = useState(false)
  const [demos, setDemos] = useState<Demo[]>([])

  useEffect(() => {
    getDemos().then(setDemos, () => setDemos([]))
  }, [])

  function drop(event: DragEvent) {
    event.preventDefault()
    setDragging(false)
    const dropped = event.dataTransfer.files[0]
    if (dropped) onFile(dropped)
  }

  async function openDemo(demo: Demo) {
    try {
      onFile(await getDemoFile(demo))
    } catch (problem) {
      onDemoError(problem as ApiError)
    }
  }

  const status = loading
    ? `Reading ${file?.name}`
    : file && !error
      ? file.name
      : dragging
        ? 'Drop it, I have got it'
        : 'Drop your incident export here'

  return (
    <Section id="input" title="Input data" tone="plain">
      <div className="grid gap-x-12 gap-y-12 lg:grid-cols-[1.25fr_1fr]">
        <div
          className={`dropzone ${dragging ? 'is-dragging' : ''}`}
          onDragOver={(event) => {
            event.preventDefault()
            setDragging(true)
          }}
          onDragLeave={(event) => {
            if (!event.currentTarget.contains(event.relatedTarget as Node | null))
              setDragging(false)
          }}
          onDrop={drop}
        >
          <Blip
            mood={loading ? 'busy' : dragging ? 'alert' : file && !error ? 'happy' : 'idle'}
            className="w-44 sm:w-56"
          />
          <p className="mt-6 max-w-full font-display text-4xl leading-none font-extrabold text-balance break-words sm:text-5xl">
            {status}
          </p>
          <p className="mt-3 max-w-[42ch] text-lg leading-snug">
            CSV, XLSX or XLS from ServiceNow or another ITSM tool, up to 10 MB. On a phone, choose
            the file from Files or Downloads.
          </p>
          <button
            type="button"
            className="button button-primary mt-6"
            onClick={() => input.current?.click()}
          >
            {file ? <RotateCcw aria-hidden size={22} /> : <FolderOpen aria-hidden size={22} />}
            {file ? 'Choose another file' : 'Choose file'}
          </button>
          <input
            ref={input}
            type="file"
            accept=".csv,.xlsx,.xls"
            aria-label="Incident export file (CSV, XLSX or XLS)"
            className="sr-only"
            tabIndex={-1}
            onChange={(event) => {
              const chosen = event.target.files?.[0]
              event.target.value = '' // so the same file can be chosen again
              if (chosen) onFile(chosen)
            }}
          />
          <p role="status" className="sr-only">
            {loading ? status : ''}
          </p>
        </div>

        <div>
          <h3 className="heading-3">Try it with sample incident exports</h3>
          <p className="mt-2 text-lg leading-snug">
            Three synthetic datasets. Open one here, or download it and upload it yourself.
          </p>
          <ul className="mt-5 grid gap-3">
            {demos.map((demo) => (
              <li key={demo.id} className="demo">
                <button
                  type="button"
                  className="demo-open"
                  disabled={loading}
                  onClick={() => openDemo(demo)}
                >
                  <FileSpreadsheet aria-hidden size={26} className="shrink-0" />
                  <span className="min-w-0">
                    <span className="block text-lg leading-tight font-bold">
                      <span className="sr-only">Open </span>
                      {demo.label}
                    </span>
                    <span className="block leading-snug">{demo.description}</span>
                  </span>
                </button>
                <a
                  href={demoUrl(demo)}
                  download={demo.file}
                  className="demo-download"
                  aria-label={`Download ${demo.label}`}
                  title={`Download ${demo.file}`}
                >
                  <Download aria-hidden size={22} />
                </a>
              </li>
            ))}
          </ul>
        </div>
      </div>

      {error && (
        <div className="mt-10">
          <Notice message={uploadMessage(error)} role="alert">
            {error.columns.length > 0 && (
              <ul className="mt-4 flex flex-wrap gap-2">
                {error.columns.map((column) => (
                  <li key={column} className="chip">
                    {column}
                  </li>
                ))}
              </ul>
            )}
            {(error.code === 'network' || error.code === 'internal_error') && file && (
              <button
                type="button"
                className="button button-quiet mt-5"
                onClick={() => onFile(file)}
              >
                <RotateCcw aria-hidden size={20} />
                Try again
              </button>
            )}
            {error.message && error.columns.length === 0 && (
              <p className="mt-4 text-base break-words">Details: {error.message}</p>
            )}
          </Notice>
        </div>
      )}

      <div className="mt-16">
        <h3 className="heading-3">Prepare a clean incident export</h3>
        <dl className="mt-5 grid gap-x-12 gap-y-6 md:grid-cols-3">
          {GUIDANCE.map((item) => (
            <div key={item.title} className="border-t-4 border-ink pt-3">
              <dt className="text-lg font-bold">{item.title}</dt>
              <dd className="mt-1 leading-snug break-words">{item.text}</dd>
            </div>
          ))}
        </dl>
      </div>
    </Section>
  )
}
