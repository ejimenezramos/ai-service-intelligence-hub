import { ArrowDown, ArrowUp, ArrowUpDown, Download, Search } from 'lucide-react'
import { useMemo, useState } from 'react'
import type { Row } from '../api/types'

export type Column = {
  key: string
  label: string
  /** Shown as a tooltip on the header. */
  help?: string
  wide?: boolean
  decimals?: number
  badge?: (value: string) => string
}

const PAGE = 50

function toCsv(columns: Column[], rows: Row[]): string {
  const cell = (value: unknown) => {
    let text = String(value ?? '')
    if (/^[=+\-@\t\r]/.test(text) && typeof value === 'string') text = `'${text}` // no formulas
    return /[",\n\r]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text
  }
  return [
    columns.map((column) => column.key).join(','),
    ...rows.map((row) => columns.map((column) => cell(row[column.key])).join(',')),
  ].join('\r\n')
}

export function DataTable({
  label,
  fileName,
  columns,
  rows,
  total,
}: {
  label: string
  fileName: string
  columns: Column[]
  rows: Row[]
  /** Set when the server sent fewer rows than the file has. */
  total?: number
}) {
  const [query, setQuery] = useState('')
  const [sort, setSort] = useState<{ key: string; descending: boolean } | null>(null)
  const [limit, setLimit] = useState(PAGE)

  const visible = useMemo(() => {
    const words = query.trim().toLowerCase()
    const found = words
      ? rows.filter((row) =>
          columns.some((column) =>
            String(row[column.key] ?? '')
              .toLowerCase()
              .includes(words),
          ),
        )
      : rows
    if (!sort) return found
    return found.toSorted((a, b) => {
      const [x, y] = [a[sort.key] ?? '', b[sort.key] ?? '']
      const order =
        typeof x === 'number' && typeof y === 'number'
          ? x - y
          : String(x).localeCompare(String(y), 'en', { numeric: true })
      return sort.descending ? -order : order
    })
  }, [rows, columns, query, sort])

  function sortBy(key: string) {
    setSort((now) =>
      now?.key !== key
        ? { key, descending: false }
        : now.descending
          ? null
          : { key, descending: true },
    )
  }

  function download() {
    const url = URL.createObjectURL(
      new Blob(['\ufeff', toCsv(columns, visible)], { type: 'text/csv;charset=utf-8' }),
    )
    const link = document.createElement('a')
    link.href = url
    link.download = fileName
    link.click()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
  }

  return (
    <div>
      <div className="flex flex-wrap items-center gap-3">
        <label className="search">
          <Search aria-hidden size={20} />
          <input
            type="search"
            value={query}
            placeholder="Search"
            aria-label={`Search in ${label}`}
            onChange={(event) => {
              setQuery(event.target.value)
              setLimit(PAGE)
            }}
          />
        </label>
        <button type="button" className="button button-quiet" onClick={download}>
          <Download aria-hidden size={20} />
          Download CSV
        </button>
        <p role="status" className="ml-auto">
          {visible.length === rows.length
            ? `${rows.length} rows`
            : `${visible.length} of ${rows.length} rows`}
        </p>
      </div>
      <div className="table-frame" role="region" aria-label={label} tabIndex={0}>
        <table>
          <thead>
            <tr>
              {columns.map((column) => {
                const active = sort?.key === column.key
                const Icon = !active ? ArrowUpDown : sort.descending ? ArrowDown : ArrowUp
                return (
                  <th
                    key={column.key}
                    scope="col"
                    aria-sort={active ? (sort.descending ? 'descending' : 'ascending') : undefined}
                  >
                    <button type="button" title={column.help} onClick={() => sortBy(column.key)}>
                      {column.label}
                      <Icon aria-hidden size={15} className={active ? '' : 'opacity-60'} />
                    </button>
                  </th>
                )
              })}
            </tr>
          </thead>
          <tbody>
            {visible.slice(0, limit).map((row, index) => (
              <tr key={index}>
                {columns.map((column) => {
                  const value = row[column.key]
                  const text =
                    typeof value === 'number' && column.decimals !== undefined
                      ? value.toFixed(column.decimals)
                      : String(value ?? '')
                  return (
                    <td
                      key={column.key}
                      className={`${column.wide ? 'is-wide' : ''} ${typeof value === 'number' ? 'is-number' : ''}`}
                    >
                      {column.badge ? (
                        <span className="badge">
                          <span className={`dot dot-${column.badge(text)}`} />
                          {text}
                        </span>
                      ) : (
                        text
                      )}
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
        {visible.length === 0 && (
          <p className="p-6 text-lg">
            Nothing matches “{query}”. Not every search needs an incident.
          </p>
        )}
      </div>
      {visible.length > limit && (
        <button
          type="button"
          className="button button-quiet mt-3"
          onClick={() => setLimit(limit + PAGE)}
        >
          Show {Math.min(PAGE, visible.length - limit)} more
        </button>
      )}
      {total !== undefined && total > rows.length && (
        <p className="mt-3">
          The table shows the first {rows.length.toLocaleString('en')} of{' '}
          {total.toLocaleString('en')} rows. Every row counts in the metrics, charts and AI
          analysis.
        </p>
      )}
    </div>
  )
}
