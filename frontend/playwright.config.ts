import { defineConfig } from '@playwright/test'

// Runs the production build served by the real API. No AI key is set, so the
// analysis goes through the whole provider chain and uses no quota.
const python = process.env.PYTHON || 'python'

export default defineConfig({
  testDir: './e2e',
  forbidOnly: Boolean(process.env.CI),
  retries: process.env.CI ? 1 : 0,
  use: {
    baseURL: 'http://127.0.0.1:4174',
    launchOptions: { executablePath: process.env.CHROMIUM_PATH || undefined },
    trace: 'retain-on-failure',
  },
  webServer: {
    command: `npm run build && cd ../backend && ${python} -m uvicorn api.main:app --port 4174`,
    url: 'http://127.0.0.1:4174/api/health',
    env: {
      STATIC_DIR: '../frontend/dist',
      AI_REQUESTS_PER_10_MINUTES: '1000',
      INTELLIGENCE_HUB_GEMINI_API_KEY: '',
      GEMINI_API_KEY_2: '',
      INTELLIGENCE_HUB_HF_TOKEN: '',
      INTELLIGENCE_HUB_HUGGING_FACE_TOKEN: '',
    },
  },
})
