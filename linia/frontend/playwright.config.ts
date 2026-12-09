import { defineConfig } from '@playwright/test'

// The end-to-end test starts three programs:
//   1. fake model services (tests/fake_models.py) on port 8199
//   2. the Linia backend on port 8788, with an empty temporary data folder
//   3. the Vite dev server on port 5174, passing /api to the backend
// Other ports than in development (8787, 5173), so the test can run next to a
// running copy of the app.

export default defineConfig({
  testDir: './tests',
  fullyParallel: false,
  workers: 1,
  use: {
    baseURL: 'http://127.0.0.1:5174',
    viewport: { width: 1440, height: 1000 },
    screenshot: 'only-on-failure',
  },
  webServer: [
    {
      command: '../../../.venv/bin/python -m uvicorn fake_models:app --port 8199',
      cwd: './tests',
      url: 'http://127.0.0.1:8199/health',
    },
    {
      command: 'OCR_DATA_DIR=$(mktemp -d) OCR_MODELS_CONFIG=linia/frontend/tests/models.e2e.yaml'
        + ' OCR_COMPOSE_PATH=/nonexistent OCR_CORRECTOR_URL= OCR_ALLOWED_ORIGINS=http://127.0.0.1:5174'
        + ' .venv/bin/python -m uvicorn linia.backend.api.app:create_app --factory --port 8788',
      cwd: '../..',
      url: 'http://127.0.0.1:8788/api/health',
    },
    {
      command: 'LINIA_API=http://127.0.0.1:8788 npx vite --host 127.0.0.1 --port 5174 --strictPort',
      url: 'http://127.0.0.1:5174',
    },
  ],
})
