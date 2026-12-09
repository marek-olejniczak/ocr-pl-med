import { defineConfig } from 'vitest/config'
import react from '@vitejs/plugin-react'

// During development Vite serves the app on port 5173 and passes /api calls
// to the backend. LINIA_API changes where the backend is (default: port 8787).
const backend = process.env.LINIA_API || 'http://127.0.0.1:8787'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: { '/api': backend },
  },
  // unit tests sit next to the code; tests/ holds the Playwright browser test
  test: { include: ['src/**/*.test.ts'] },
})
