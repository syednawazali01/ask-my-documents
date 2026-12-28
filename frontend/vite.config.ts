import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Proxies /api requests to the NestJS backend during development.
// The Gemini API key stays on the backend only—never in frontend code.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://localhost:3000',
        changeOrigin: true,
      },
    },
  },
  preview: {
    port: 4173,
    proxy: {
      '/api': {
        target: 'http://localhost:3000',
        changeOrigin: true,
      },
    },
  },
});
