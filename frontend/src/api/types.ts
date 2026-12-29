export type Row = Record<string, string | number | null>
export type Count = { label: string; count: number }

export type Overview = {
  metrics: {
    total: number
    open_incidents: number
    critical_high: number
    reopened: number
    recurring: number
    p1_candidates: number
  }
  signal: { main_recommendation: string; top_service: string; top_root_cause: string }
  table_row_limit: number
  preview: Row[]
  patterns: Row[]
  backlog: Row[]
  charts: {
    priority: Count[]
    service: Count[]
    root_cause: Count[]
    backlog_priority: Count[]
  }
}

export type Source = 'gemini' | 'hugging_face' | 'backend_fallback'
export type Failure = { provider: 'gemini' | 'hugging_face'; reason: string }

export type Email = {
  audience: string
  subject: string
  content: string
  stakeholder_summary: string
  impact_summary: string
  gmail_link: string
  outlook_link: string
  mailto_link: string
}

export type Call = {
  title: string
  purpose: string
  stakeholder_summary: string
  calendar_link: string
  outlook_calendar_link: string
  ics_link: string
  ics_filename: string
}

export type Insights = {
  source: Source
  brief_title: string
  failures: Failure[]
  decision: {
    executive_summary: string
    stakeholder_message: string
    key_patterns: string[]
    backlog_priorities: string[]
    probable_root_causes: string[]
    leadership_actions: string[]
  }
  emails: Email[]
  calls: Call[]
}

export type Progress = { stage: Source; reason?: string }
export type Demo = { id: string; label: string; description: string; file: string }
