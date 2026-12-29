import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { expect, test, vi } from 'vitest'
import { DataTable } from './DataTable'

const columns = [
  { key: 'id', label: 'Incident' },
  { key: 'score', label: 'Score', decimals: 2 },
]
const rows = [
  { id: 'B-10', score: 10 },
  { id: '=SUM(A1)', score: 9.5 },
  { id: 'A, "one"', score: null },
]
const cells = () =>
  screen
    .getAllByRole('row')
    .slice(1)
    .map((row) => within(row).getAllByRole('cell')[0]!.textContent)

test('sorts numbers as numbers, both ways, and goes back to the original order', async () => {
  render(<DataTable label="Test" fileName="t.csv" columns={columns} rows={rows} />)
  const header = screen.getByRole('button', { name: 'Score' })
  await userEvent.click(header)
  expect(cells().slice(-2)).toEqual(['=SUM(A1)', 'B-10'])
  expect(screen.getByRole('columnheader', { name: 'Score' })).toHaveAttribute(
    'aria-sort',
    'ascending',
  )
  await userEvent.click(header)
  expect(cells()[0]).toBe('B-10')
  await userEvent.click(header)
  expect(cells()).toEqual(rows.map((row) => row.id))
})

test('searches in every column', async () => {
  render(<DataTable label="Test" fileName="t.csv" columns={columns} rows={rows} />)
  await userEvent.type(screen.getByRole('searchbox'), 'b-1')
  expect(cells()).toEqual(['B-10'])
  expect(screen.getByRole('status')).toHaveTextContent('1 of 3 rows')
})

test('the CSV export quotes text and disarms formulas', async () => {
  let blob: Blob | undefined
  URL.createObjectURL = vi.fn((value: Blob) => {
    blob = value
    return 'blob:x'
  }) as typeof URL.createObjectURL
  URL.revokeObjectURL = vi.fn()
  HTMLAnchorElement.prototype.click = vi.fn()
  render(<DataTable label="Test" fileName="t.csv" columns={columns} rows={rows} />)
  await userEvent.click(screen.getByRole('button', { name: 'Download CSV' }))
  expect((await blob!.text()).replace('\ufeff', '')).toBe(
    `id,score\r\nB-10,10\r\n'=SUM(A1),9.5\r\n"A, ""one""",`,
  )
})

test('says when the server sent only part of the file', () => {
  render(<DataTable label="Test" fileName="t.csv" columns={columns} rows={rows} total={5000} />)
  expect(screen.getByText(/first 3 of 5,000 rows/)).toBeInTheDocument()
})
