import { defineConfig } from 'vite';

export default defineConfig({
  server: {
    host: '0.0.0.0',
    port: 5173,
    proxy: {
      '/health': 'http://127.0.0.1:8000',
      '/ready': 'http://127.0.0.1:8000',
      '/corpus': 'http://127.0.0.1:8000',
      '/ingest': 'http://127.0.0.1:8000',
      '/research': 'http://127.0.0.1:8000',
      '/signals': 'http://127.0.0.1:8000',
      '/backtest': 'http://127.0.0.1:8000',
      '/demo': 'http://127.0.0.1:8000'
    }
  }
});
