**Live app: https://ai-service-intelligence-hub.up.railway.app/**

# AI Service Intelligence Hub

[![CI](https://github.com/ejimenezramos/ai-service-intelligence-hub/actions/workflows/ci.yml/badge.svg)](https://github.com/ejimenezramos/ai-service-intelligence-hub/actions/workflows/ci.yml)

**AI-powered operational intelligence for enterprise incident analysis, executive-ready insights, and stakeholder-aware communication workflows.**

Upload a ServiceNow-like incident export and the app finds the patterns, ranks the backlog, writes a decision brief with AI and drafts the emails and calls that follow. Everything that can be calculated is calculated with explainable rules; AI is used only for the writing, and the app still answers when no AI provider does.

![Home page](docs/screenshots/home-light.png)

| Operational overview | Visual insights |
| --- | --- |
| ![Operational overview](docs/screenshots/overview.png) | ![Visual insights](docs/screenshots/visual-insights.png) |

## What It Does

1. **Input data**: CSV, XLSX or XLS, by drag and drop or file picker. Three synthetic datasets can be opened with one click or downloaded.
2. **Operational overview**: total, open, critical/high, reopened, recurring and P1-candidate incidents, a rule-based recommendation and a preview of the enriched file. A call to action leads straight to the AI analysis.
3. **Incident workspace**: recurring patterns, backlog ranked by value/effort, four charts and leadership guidance. Tables can be sorted, searched and exported to CSV.
4. **AI analysis**: Gemini first, Hugging Face if Gemini fails, built-in rules if both do. The page reports each step live.
5. **Communication assistant**: two email drafts (Gmail, Outlook, mail app on phones) and two call suggestions (Google Calendar, Outlook/Teams with an `.ics` file).
6. **Decision brief**: executive summary, key patterns, backlog priorities, probable root causes, leadership actions and a stakeholder message. The title always says who wrote it.

## Problem Space

Enterprise service teams often manage incident data that contains strong signals but weak storytelling:

- Recurring technical issues are buried inside ticket noise.
- Executives need concise business impact, not raw operational logs.
- Stakeholders need coordinated communication during service degradation.
- Backlog prioritization often lacks clear evidence from incident history.
- AI analysis must remain resilient when provider quotas, latency, or availability become constraints.

This MVP demonstrates how an AI-native operations hub can bridge incident management, leadership communication, and continuous improvement.

## Architecture

```text
Browser (React + TypeScript)
   |  the export travels with each request; nothing is stored on the server
   v
FastAPI  /api/incidents/overview   validation, enrichment, scoring (pandas)
         /api/incidents/insights   progress and result, streamed line by line
   |
   +--> Gemini --(fails)--> Hugging Face --(fails)--> built-in decision brief
```

FastAPI also serves the compiled interface, so production is one Docker image and one Railway service.

### Provider Strategy

| Order | Provider | Used when |
| --- | --- | --- |
| 1 | Gemini, through `google-genai` | Always tried first. Retried once when it is overloaded or answers with invalid JSON |
| 2 | Hugging Face router, up to several models | Gemini reports quota, availability, access, request or format problems |
| 3 | Rules in `executive_summary.py` | Both providers failed |

### Errors People Can Read

The backend classifies every failure and the interface explains it with a light title, the facts and the next step. Provider details stay in the logs.

| Situation | What the user reads |
| --- | --- |
| Required columns are missing | "8 columns called in sick", with the list of columns |
| The file has no rows | "Zero incidents. Congratulations?" |
| Gemini has no quota left | "Gemini has used up its quota", and that Hugging Face wrote the analysis |
| No provider answers | "Both AIs are off duty", and that the built-in rules wrote the brief |

### Prompt Strategy

The system sends compact operational context rather than full raw exports. It prioritizes:

- aggregate distributions,
- top impacted services,
- probable root causes,
- recurrence patterns,
- selected high-value incident examples,
- structured JSON output for predictable rendering.

This keeps AI usage practical for free-tier development while preserving useful business analysis.

### Privacy and Abuse Protection

- API keys exist only as environment variables on the server.
- Uploaded files are processed in memory and are not saved.
- Files are limited to 10 MB. AI requests are limited per visitor and per day.
- Responses carry a Content Security Policy and other security headers. CSV exports neutralize spreadsheet formulas.

A prioritized sample of the incidents is sent to the AI provider, so do not upload confidential data to the public demo.

## Demo Datasets

The repository includes three curated sample datasets under `backend/data/`:

| Dataset | Format | Scenario | Analysis Signal |
| --- | --- | --- | --- |
| `sample_incidents_org1.csv` | CSV | Retail / E-commerce | Checkout degradation, payment latency, login recurrence, revenue impact |
| `sample_incidents_org2.xlsx` | Excel | Healthcare / Hospital | EHR instability, lab result delays, clinical operations and compliance risk |
| `sample_incidents_org3.csv` | CSV | B2B SaaS Platform | Kubernetes pressure, API degradation, OAuth issues, tenant isolation risk |

Each dataset keeps the same schema so the parser, dashboards, AI analysis, and Communication Assistant work consistently across industries.

You can also upload your own export if it has the columns described in [`backend/data/README.md`](backend/data/README.md).

## Technical Stack

| Area | Technologies |
| --- | --- |
| Frontend | React 19, TypeScript, Vite, Tailwind CSS 4, Motion |
| Backend | Python 3.13, FastAPI, Uvicorn, pandas, openpyxl |
| AI | Gemini (Google GenAI SDK), Hugging Face Inference router |
| Quality | pytest, Ruff, Vitest, Testing Library, Oxlint, Playwright, axe-core |
| Delivery | Docker, GitHub Actions, Railway |

## Design

The interface has its own visual language: signal yellow, cobalt and raspberry, oversized Sofia Sans Extra Condensed headlines, and Blip, a siren that watches the pointer while idle, spins during the analysis and sweats when something fails.

- Light theme by default; dark theme on request, remembered in the browser.
- WCAG 2.2 AA is the target. axe-core checks both themes at 1440, 820, 390 and 320 px on every push. Automated checks do not replace a manual audit.
- Animations stop when the system asks for reduced motion. Chart colors were checked for color blindness and every value is also written.

## Project Structure

```text
.
├── backend/
│   ├── api/            # FastAPI: endpoints, provider chain, limits
│   ├── src/            # Analysis rules, AI engine, communication drafts
│   ├── prompts/        # Prompt template
│   ├── data/           # Demo incident datasets
│   └── tests/          # pytest
├── frontend/
│   ├── src/            # React + TypeScript interface
│   └── e2e/            # Playwright and axe-core
├── legacy/             # First version of the interface, in Streamlit
├── .github/workflows/  # CI
└── Dockerfile
```

## Running Locally

Requirements: Python 3.11+ and Node.js 22+.

```bash
# Terminal 1: API on http://127.0.0.1:8000 (docs in /api/docs)
cp .env.example .env          # add your keys; without them the built-in rules answer
cd backend
python -m venv .venv
source .venv/bin/activate     # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
uvicorn api.main:app --reload

# Terminal 2: interface on http://localhost:5173
cd frontend
npm install
npm run dev
```

Or the production image:

```bash
docker build -t intelligence-hub .
docker run --env-file .env -p 8000:8000 intelligence-hub
```

### Environment Variables

| Variable | Purpose |
| --- | --- |
| `INTELLIGENCE_HUB_GEMINI_API_KEY` | Gemini key (`GEMINI_API_KEY_2` still works) |
| `INTELLIGENCE_HUB_GEMINI_MODEL` | Gemini model, `gemini-2.5-flash-lite` by default |
| `INTELLIGENCE_HUB_HF_TOKEN` | Hugging Face token |
| `INTELLIGENCE_HUB_HF_MODEL` | Main Hugging Face model |
| `INTELLIGENCE_HUB_HF_FALLBACK_MODELS` | Other models to try, separated by commas |
| `AI_REQUESTS_PER_10_MINUTES`, `AI_REQUESTS_PER_DAY` | Limits per visitor (10) and in total (300) |
| `TRUSTED_IP_HEADER` | Header with the visitor's address. `x-real-ip` on Railway |

## Tests

```bash
cd backend && ruff check . && pytest
cd frontend && npm run typecheck && npm run lint && npm test
cd frontend && npx playwright install chromium && npm run test:e2e
```

The backend tests pin the results of the three demo datasets to those of the original Streamlit version, so the redesign cannot change the analysis. The browser tests run the real API with the real interface.

## CI/CD

Every push to `main` and every pull request runs [`ci.yml`](.github/workflows/ci.yml):

1. **Backend**: Ruff and pytest.
2. **Frontend**: type check, Oxlint, Vitest and production build.
3. **Browser**: complete workflow and accessibility with Playwright.
4. **Docker**: builds the image, starts it and analyzes a demo file.

Railway is connected to `main`, waits for the checks and then deploys. If one fails, the current version stays online.

## First Version

The project started as a Streamlit app, kept in [`legacy/`](legacy). It shares the analysis code in `backend/src`:

```bash
pip install -r legacy/requirements.txt
streamlit run legacy/app.py
```

## Roadmap

- ServiceNow and Jira connectors for live incident ingestion
- Role-aware executive, technical, and customer-facing communication modes
- Observability integrations for incident correlation
- Multi-agent analysis for root cause, backlog, and stakeholder workflows
- Persistent workspace history and saved decision briefs
- Enterprise authentication and multi-tenant access controls
- Exportable leadership briefings for operational reviews

## Portfolio Positioning

This MVP is built to demonstrate more than coding ability. It shows how AI product thinking, enterprise UX, prompt design, fallback architecture, and operational data modeling can come together into a credible SaaS prototype for AI-enabled service leadership.
