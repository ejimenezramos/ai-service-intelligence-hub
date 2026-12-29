/** Status colours are always shown next to their label, never alone. */
export function priorityTone(value: string): string {
  const text = value.toLowerCase()
  if (text.includes('critical')) return 'critical'
  if (text.includes('high')) return 'high'
  if (text.includes('medium')) return 'medium'
  if (text.includes('low')) return 'low'
  return 'other'
}

export function impactTone(value: string): string {
  const text = value.toLowerCase()
  if (text.startsWith('high')) return 'critical'
  if (text.startsWith('medium')) return 'high'
  return 'low'
}

export function signalTone(value: string): string {
  if (value === 'Concentrated') return 'critical'
  if (value === 'Recurring') return 'high'
  return 'low'
}
