import { SAMPLE_DATA } from './components/sampleData.js';
import { initFxControls } from './fx/fxControls.js';
import { initFisheyeLens } from './fx/fisheyeLens.js';
import { initLiquidTitleReveal } from './fx/liquidTitleReveal.js';
import { initBackgroundCanvas } from './fx/backgroundCanvas.js';
import {
  initWireframeSystem,
  triggerRenderPass,
  updateValidationWireframe,
} from './fx/wireframeRender.js';
import {
  animateNumberCountUp,
  bindEvidenceInteractions,
  createEmptyIllustrationHtml,
  createHorizonPillHtml,
  renderCalibrationChart,
  renderConfidenceGauge,
  renderModelCard,
  renderOutcomesDotPlot,
  renderSampleSizeGauge,
  renderSignalLegend,
  renderToneMeter,
  renderTrailNodeMap,
  stampElement,
  updatePipelinePlotter,
} from './fx/dataVisuals.js';

const appState = {
  currentResearch: null,
  signals: [],
  backtest: null,
  modelCard: null,
  modelCardOffline: false,
  isLiveBackend: false,
  isSample: true,
  activeView: 'overview',
  corpus: { total_chunks: 0, embedded_chunks: 0, total_docs: 0, graph_nodes: 0, graph_edges: 0, tickers: [] },
  activeIngestJobId: null,
  trackerError: false,
  trackerDismissed: false,
  lastResearchStage: 'checking',
};

let initialSamplePromise = null;

async function apiFetch(url, options = {}) {
  const headers = new Headers(options.headers || {});
  const savedKey = window.sessionStorage.getItem('thinkalpha_api_key');
  if (savedKey && !headers.has('X-API-Key')) {
    headers.set('X-API-Key', savedKey);
  }
  let response = await fetch(url, { ...options, headers });
  if (response.status === 401) {
    const entered = window.prompt('This workspace requires an API key (ALPHA_API_KEY):');
    if (entered && entered.trim()) {
      window.sessionStorage.setItem('thinkalpha_api_key', entered.trim());
      headers.set('X-API-Key', entered.trim());
      response = await fetch(url, { ...options, headers });
    }
  }
  return response;
}

document.addEventListener('DOMContentLoaded', async () => {
  initFxControls();
  initFisheyeLens();
  initBackgroundCanvas();
  initLiquidTitleReveal();
  initWireframeSystem();
  renderSignalLegend(document.getElementById('signal-legend'));

  bindNavigation();
  bindLanding();
  bindResearchForm();
  bindExamples();
  bindSignalFilters();
  bindIngestion();
  bindBannerDismiss();
  document.querySelector('.advanced-card')?.addEventListener('toggle', (event) => {
    const summary = event.currentTarget.querySelector('summary');
    if (summary) summary.textContent = event.currentTarget.open ? 'Hide reasoning trail' : 'Show reasoning trail';
  });
  document.getElementById('btn-seed-sample')?.addEventListener('click', () => loadSampleData(true));
  document.getElementById('research-ticker')?.addEventListener('input', updateCutoffHint);
  document.getElementById('research-cutoff')?.addEventListener('change', updateCutoffHint);

  await checkBackendStatus();
  await Promise.all([refreshCorpus(), refreshModelCard(), loadSampleData(false)]);
});

function bindBannerDismiss() {
  document.getElementById('btn-dismiss-tracker')?.addEventListener('click', () => {
    appState.trackerDismissed = true;
    const tracker = document.getElementById('job-tracker');
    if (tracker) tracker.hidden = true;
  });
  document.getElementById('btn-dismiss-ingest-toast')?.addEventListener('click', () => {
    const toast = document.getElementById('ingest-toast');
    if (toast) toast.hidden = true;
  });
}

function bindLanding() {
  document.getElementById('btn-enter-workspace')?.addEventListener('click', () => {
    document.getElementById('workspace')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    setTimeout(() => document.getElementById('research-ticker')?.focus(), 450);
  });
}

function bindNavigation() {
  document.querySelectorAll('.view-tab').forEach((button) => {
    button.addEventListener('click', (event) => {
      const view = event.currentTarget?.dataset?.view || button.dataset.view;
      if (view) switchView(view);
    });
  });
}

function switchView(view) {
  appState.activeView = view;
  document.querySelectorAll('.view-tab').forEach((button) => {
    const isActive = button.dataset.view === view;
    button.classList.toggle('active', isActive);
    button.setAttribute('aria-pressed', String(isActive));
  });
  document.querySelectorAll('[data-view-panel]').forEach((panel) => {
    const isMatch = panel.dataset.viewPanel === view;
    panel.hidden = !isMatch;
    panel.classList.toggle('active', isMatch);
    if (isMatch) {
      triggerRenderPass(panel, `VIEW // ${view.toUpperCase()}`);
    }
  });
  syncTrackerVisibility();
  const workspace = document.getElementById('workspace');
  if (workspace) {
    const rect = workspace.getBoundingClientRect();
    if (rect.top > window.innerHeight * 0.65) {
      workspace.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  }
}

function syncTrackerVisibility() {
  const tracker = document.getElementById('job-tracker');
  if (!tracker) return;
  if (appState.trackerError) {
    tracker.hidden = appState.trackerDismissed || appState.activeView !== 'overview';
  }
}

function bindResearchForm() {
  document.getElementById('research-form')?.addEventListener('submit', async (event) => {
    event.preventDefault();
    const ticker = document.getElementById('research-ticker').value.trim().toUpperCase();
    const cutoff = document.getElementById('research-cutoff').value;
    const question = document.getElementById('research-question').value.trim();
    await runResearch(ticker, cutoff, question);
  });
}

function bindExamples() {
  document.querySelectorAll('.example-link').forEach((button) =>
    button.addEventListener('click', () => {
      document.getElementById('research-ticker').value = button.dataset.ticker || '';
      document.getElementById('research-cutoff').value = button.dataset.cutoff || '';
      document.getElementById('research-question').value = button.dataset.q || '';
      updateCutoffHint();
      document.getElementById('research-question').focus();
    }),
  );
}

function bindSignalFilters() {
  document.getElementById('filter-direction')?.addEventListener('change', renderSignals);
  document.getElementById('filter-confidence')?.addEventListener('input', (event) => {
    document.getElementById('filter-confidence-val').textContent = `${event.target.value}%`;
    renderSignals();
  });
}

const TICKER_CIK_MAP = {
  AAPL: '0000320193',
  NVDA: '0001045810',
  MSFT: '0000789019',
  GOOGL: '0001652044',
  GOOG: '0001652044',
  AMZN: '0001018724',
  META: '0001326801',
  TSLA: '0001318605',
  AMD: '0000002488',
  INTC: '0000050863',
  SPY: '0000884394',
};

function setIngestProgress({ stage = 'Starting…', message = '', progress = 0, state = 'running', stageKey = 'queued' }) {
  const pct = Math.max(0, Math.min(100, Math.round(progress || 0)));
  const wrap = document.getElementById('ingest-progress-wrap');
  const stageEl = document.getElementById('ingest-progress-stage');
  const pctEl = document.getElementById('ingest-progress-pct');
  const barEl = document.getElementById('ingest-progress-bar');
  const textEl = document.getElementById('ingest-progress-text');

  if (wrap) wrap.hidden = false;
  if (stageEl) stageEl.textContent = stage;
  if (pctEl) pctEl.textContent = `${pct}%`;
  if (barEl) barEl.style.width = `${pct}%`;
  if (textEl) textEl.textContent = message;

  const toast = document.getElementById('ingest-toast');
  const toastTitle = document.getElementById('ingest-toast-title');
  const toastPct = document.getElementById('ingest-toast-pct');
  const toastSub = document.getElementById('ingest-toast-subtext');
  const toastBar = document.getElementById('ingest-toast-bar');
  if (toast) {
    toast.hidden = false;
    toast.classList.toggle('error', state === 'error');
    toast.classList.toggle('warning', state === 'warning');
    toast.classList.toggle('done', state === 'done');
    if (state === 'done') stampElement(toast);
  }
  if (toastTitle) toastTitle.textContent = stage;
  if (toastPct) toastPct.textContent = state === 'error' ? '!' : `${pct}%`;
  if (toastSub) toastSub.textContent = message;
  if (toastBar) toastBar.style.width = `${pct}%`;
  updatePipelinePlotter(document.getElementById('ingest-plotter'), 'ingest', stageKey, state);
}

function bindIngestion() {
  const dialog = document.getElementById('ingest-dialog');
  const closeBtn = document.getElementById('btn-close-ingest');
  const cancelBtn = document.getElementById('btn-cancel-ingest');
  const openBtn = document.getElementById('btn-open-ingest');
  const form = document.getElementById('ingest-form');
  const ingestTicker = document.getElementById('ingest-ticker');
  const ingestCik = document.getElementById('ingest-cik');

  const closeDialog = () => dialog?.close();

  const syncCikForTicker = (sym) => {
    if (!ingestCik) return;
    const t = (sym || '').trim().toUpperCase();
    if (TICKER_CIK_MAP[t]) {
      ingestCik.value = TICKER_CIK_MAP[t];
      ingestCik.dataset.autoCik = 'true';
    } else if (ingestCik.dataset.autoCik !== 'false' || !ingestCik.value.trim()) {
      ingestCik.value = '';
      ingestCik.dataset.autoCik = 'true';
    }
  };

  if (ingestCik) {
    ingestCik.dataset.autoCik = 'true';
    ingestCik.addEventListener('input', () => {
      ingestCik.dataset.autoCik = ingestCik.value.trim() ? 'false' : 'true';
    });
  }

  openBtn?.addEventListener('click', () => {
    const banner = document.getElementById('ingest-result-banner');
    if (banner && !appState.activeIngestJobId) {
      banner.hidden = true;
      banner.classList.remove('error', 'warning');
    }
    const progressWrap = document.getElementById('ingest-progress-wrap');
    if (progressWrap && !appState.activeIngestJobId) {
      progressWrap.hidden = true;
    }
    const currentTicker = document.getElementById('research-ticker')?.value?.trim()?.toUpperCase();
    if (currentTicker && ingestTicker && !appState.activeIngestJobId) {
      ingestTicker.value = currentTicker;
      syncCikForTicker(currentTicker);
    }
    dialog?.showModal();
  });

  ingestTicker?.addEventListener('input', (e) => {
    syncCikForTicker(e.target.value);
  });

  closeBtn?.addEventListener('click', (e) => {
    e.preventDefault();
    e.stopPropagation();
    closeDialog();
  });

  cancelBtn?.addEventListener('click', (e) => {
    e.preventDefault();
    e.stopPropagation();
    closeDialog();
  });

  dialog?.addEventListener('click', (event) => {
    if (event.target === dialog) {
      closeDialog();
    }
  });

  form?.addEventListener('submit', async (event) => {
    event.preventDefault();
    const button = document.getElementById('btn-submit-ingest');
    const banner = document.getElementById('ingest-result-banner');
    const requestedTicker = document.getElementById('ingest-ticker').value.trim().toUpperCase();
    const payload = {
      cik: document.getElementById('ingest-cik').value.trim(),
      ticker: requestedTicker,
      limit: Number(document.getElementById('ingest-limit').value),
      forms: ['10-K', '10-Q'],
      build_graph: document.getElementById('ingest-graph').checked,
    };

    banner.hidden = true;
    banner.classList.remove('error', 'warning');
    button.disabled = true;
    button.textContent = 'Fetching…';
    setIngestProgress({
      stage: `Ingesting ${requestedTicker || payload.cik}`,
      message: 'Starting filing ingestion job…',
      progress: 4,
      state: 'running',
    });

    try {
      const response = await apiFetch('/ingest/sec/jobs', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });

      let data = null;
      if (response.status === 404) {
        // Fallback for older backends without async ingestion jobs
        setIngestProgress({
          stage: `Ingesting ${requestedTicker || payload.cik}`,
          message: 'Downloading and indexing filings…',
          progress: 35,
          state: 'running',
        });
        const syncResp = await apiFetch('/ingest/sec', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        });
        if (!syncResp.ok) {
          throw new Error(
            await extractErrorMessage(syncResp, 'Could not fetch filings. Check your SEC user agent and backend connection.'),
          );
        }
        data = await syncResp.json();
      } else {
        if (!response.ok) {
          throw new Error(
            await extractErrorMessage(response, 'Could not start filing ingestion. Check your backend connection.'),
          );
        }
        const job = await response.json();
        appState.activeIngestJobId = job.job_id;
        data = await pollIngestJob(job.job_id, requestedTicker || payload.cik);
      }

      const warnings = Array.isArray(data.warnings) ? data.warnings : [];
      const summaryText = formatIngestSummary(data, requestedTicker);
      banner.textContent = warnings.length ? `${summaryText} Note: ${warnings.join(' ')}` : summaryText;
      banner.classList.toggle('warning', warnings.length > 0);
      setIngestProgress({
        stage: warnings.length ? `Ingested ${data.ticker || requestedTicker} (with notes)` : `Ingested ${data.ticker || requestedTicker}`,
        message: banner.textContent,
        progress: 100,
        state: warnings.length ? 'warning' : 'done',
        stageKey: 'done',
      });

      applyIngestedTickerToForm(data.ticker || requestedTicker, data.latest_as_of);
      await Promise.all([checkBackendStatus(), refreshCorpus()]);
    } catch (err) {
      banner.classList.add('error');
      const fallback = 'Could not fetch filings. Check your SEC user agent and backend connection.';
      const msg = err instanceof Error && err.message && err.message !== 'Failed to fetch' ? err.message : fallback;
      banner.textContent = msg;
      setIngestProgress({
        stage: 'Ingestion failed',
        message: msg,
        progress: 100,
        state: 'error',
      });
    } finally {
      appState.activeIngestJobId = null;
      banner.hidden = false;
      button.disabled = false;
      button.textContent = 'Fetch filings';
    }
  });
}

function formatIngestSummary(data, fallbackTicker) {
  const ticker = data.ticker || fallbackTicker || 'ticker';
  const chunks = Number(data.chunks_indexed || 0);
  const embedded = Number(data.embedded_chunks ?? chunks);
  const edges = Number(data.graph_edges || 0);
  const skipped = Number(data.skipped_existing || 0);
  const elapsed = data.duration_seconds ? ` in ${data.duration_seconds}s` : '';
  const sourceLabel = data.source ? ` (${data.source})` : '';
  if (chunks === 0 && skipped > 0) {
    return `${ticker}: all ${skipped} recent filing${skipped === 1 ? '' : 's'} were already indexed and ready for research.`;
  }
  const skipNote = skipped ? `, ${skipped} already indexed` : '';
  const dateNote = data.latest_as_of ? ` · latest ${data.latest_as_of.slice(0, 10)}` : '';
  return `Indexed ${chunks} chunks (${embedded} embedded) and ${edges} graph relationships${sourceLabel}${elapsed}${skipNote}${dateNote}.`;
}

function formatStageLabel(stage, fallback) {
  const map = {
    queued: 'Queued',
    listing: 'Checking SEC EDGAR',
    downloading: 'Downloading filings',
    chunking: 'Parsing & chunking',
    embedding: 'Generating embeddings',
    graph: 'Building relationship graph',
    checking: 'Checking indexed filings',
    planning: 'Planning questions',
    retrieving: 'Retrieving evidence',
    reasoning: 'Reasoning over evidence',
    analysing: 'Extracting findings',
    signals: 'Generating signals',
    writing: 'Writing memorandum',
    done: 'Complete',
  };
  return map[stage] || fallback || 'Working…';
}

async function pollIngestJob(jobId, label) {
  const started = Date.now();
  for (let attempt = 0; attempt < 240; attempt += 1) {
    await new Promise((resolve) => setTimeout(resolve, 750));
    const response = await apiFetch(`/ingest/jobs/${jobId}`);
    if (!response.ok) {
      throw new Error(await extractErrorMessage(response, 'Ingestion status check failed'));
    }
    const job = await response.json();
    const elapsed = Math.round((Date.now() - started) / 1000);
    if (job.status === 'error') {
      throw new Error(job.error || job.message || 'Filing ingestion failed');
    }
    if (job.status === 'done') {
      return job.result || {};
    }
    setIngestProgress({
      stage: `${formatStageLabel(job.stage, `Ingesting ${label}`)} (${elapsed}s)`,
      message: job.message || 'Working…',
      progress: Number(job.progress || 8),
      state: 'running',
      stageKey: job.stage || 'queued',
    });
  }
  throw new Error('Filing ingestion timed out after 3 minutes.');
}

function applyIngestedTickerToForm(ticker, latestAsOf) {
  const tickerInput = document.getElementById('research-ticker');
  const cutoffInput = document.getElementById('research-cutoff');
  if (tickerInput && ticker) {
    tickerInput.value = ticker;
  }
  if (cutoffInput && latestAsOf) {
    const latestDate = String(latestAsOf).slice(0, 10);
    if (!cutoffInput.value || cutoffInput.value < latestDate) {
      cutoffInput.value = latestDate;
    }
  }
  updateCutoffHint();
}

async function checkBackendStatus() {
  let chunkCount = 0;
  let mode = 'demo';
  try {
    const response = await fetch('/health');
    appState.isLiveBackend = response.ok;
    if (response.ok) {
      const payload = await response.json();
      chunkCount = payload?.corpus?.total_chunks ?? payload?.bm25_chunks ?? 0;
      mode = payload?.mode || 'operational';
    }
  } catch {
    appState.isLiveBackend = false;
  }
  const dot = document.getElementById('status-ping');
  const text = document.getElementById('status-text');
  if (!dot || !text) return;
  if (!appState.isLiveBackend) {
    dot.className = 'status-dot error';
    text.textContent = 'Offline demo';
  } else if (mode === 'configured_unavailable') {
    dot.className = 'status-dot';
    text.textContent = 'API key missing';
  } else {
    dot.className = 'status-dot live';
    text.textContent = chunkCount > 0 ? `Online · ${chunkCount} chunks` : 'Backend online';
  }
}

async function refreshModelCard() {
  let payload = null;
  let offline = false;
  if (appState.isLiveBackend) {
    try {
      const response = await fetch('/model/card');
      if (response.ok) {
        const data = await response.json();
        if (data && data.status === 'available' && data.alpha_benchmark_oos) {
          payload = data;
        }
      }
    } catch {
      // fall through to offline snapshot
    }
  }
  if (!payload && SAMPLE_DATA.modelCard) {
    payload = SAMPLE_DATA.modelCard;
    offline = true;
  }
  appState.modelCard = payload;
  appState.modelCardOffline = offline;
  renderModelCard(document.getElementById('model-card-container'), payload, { isOfflineFallback: offline });
}

async function refreshCorpus() {
  if (!appState.isLiveBackend) {
    renderCorpus();
    return;
  }
  try {
    const response = await fetch('/corpus');
    if (response.ok) {
      appState.corpus = await response.json();
    }
  } catch {
    // ignore transient failures
  }
  renderCorpus();
  updateCutoffHint();
}

function renderCorpus() {
  const container = document.getElementById('indexed-corpus');
  if (!container) return;
  const tickers = appState.corpus?.tickers || [];
  if (!tickers.length) {
    container.innerHTML = appState.isLiveBackend
      ? '<span class="corpus-empty">No filings indexed yet. Click <strong>Add filings</strong> to load primary documents.</span>'
      : '<span class="corpus-empty">Offline preview mode. Connect backend to ingest filings.</span>';
    return;
  }
  container.innerHTML = tickers
    .map((item) => {
      const latest = item.latest_as_of ? item.latest_as_of.slice(0, 10) : '—';
      const docsLabel = `${item.docs} doc${item.docs === 1 ? '' : 's'}`;
      return `<button type="button" class="corpus-chip" data-corpus-ticker="${escapeHtml(item.ticker)}" data-corpus-latest="${escapeHtml(latest)}"><strong>${escapeHtml(item.ticker)}</strong><span>${docsLabel} · ${item.chunks} chunks · ${escapeHtml(latest)}</span></button>`;
    })
    .join('');

  container.querySelectorAll('.corpus-chip').forEach((chip) => {
    chip.addEventListener('click', () => {
      const ticker = chip.dataset.corpusTicker || '';
      const latest = chip.dataset.corpusLatest || '';
      const tickerInput = document.getElementById('research-ticker');
      const cutoffInput = document.getElementById('research-cutoff');
      if (tickerInput && ticker) tickerInput.value = ticker;
      if (cutoffInput && latest && latest !== '—') cutoffInput.value = latest;
      updateCutoffHint();
    });
  });
}

function updateCutoffHint() {
  const hint = document.getElementById('cutoff-hint');
  if (!hint) return;
  const ticker = document.getElementById('research-ticker')?.value?.trim()?.toUpperCase();
  const cutoff = document.getElementById('research-cutoff')?.value || '';
  const match = (appState.corpus?.tickers || []).find((t) => t.ticker === ticker);
  if (!match || !cutoff) {
    hint.hidden = true;
    hint.innerHTML = '';
    return;
  }
  const earliest = match.earliest_as_of ? match.earliest_as_of.slice(0, 10) : '';
  const latest = match.latest_as_of ? match.latest_as_of.slice(0, 10) : '';
  if (earliest && cutoff < earliest) {
    hint.hidden = false;
    hint.innerHTML = `Indexed <strong>${escapeHtml(ticker)}</strong> filings start at <strong>${escapeHtml(earliest)}</strong>. <button type="button" class="inline-link-btn" id="btn-use-latest-date">Use ${escapeHtml(latest)}</button>`;
    document.getElementById('btn-use-latest-date')?.addEventListener('click', () => {
      document.getElementById('research-cutoff').value = latest;
      updateCutoffHint();
    });
  } else {
    hint.hidden = true;
    hint.innerHTML = '';
  }
}

async function loadSampleData(showFeedback = false) {
  if (!showFeedback && initialSamplePromise) {
    return initialSamplePromise;
  }
  const run = async () => {
    let data = null;
    if (appState.isLiveBackend) {
      try {
        const response = await fetch('/demo/sample');
        if (response.ok) data = await response.json();
      } catch {
        /* use local fallback */
      }
    }
    if (!data) data = SAMPLE_DATA;
    appState.currentResearch = data.research;
    appState.signals = data.signals || data.research?.signals || [];
    appState.backtest = data.backtest;
    appState.isSample = true;
    if (showFeedback) {
      appState.trackerError = false;
      appState.trackerDismissed = true;
      const tracker = document.getElementById('job-tracker');
      if (tracker) tracker.hidden = true;
    }
    renderAll();
    if (showFeedback) {
      const button = document.getElementById('btn-seed-sample');
      if (button) {
        const original = button.textContent;
        button.textContent = 'Sample loaded';
        setTimeout(() => {
          button.textContent = original;
        }, 1600);
      }
    }
  };

  if (!showFeedback) {
    initialSamplePromise = run();
    return initialSamplePromise;
  }
  return run();
}

async function extractErrorMessage(response, fallback) {
  try {
    const payload = await response.json();
    if (payload && typeof payload.detail === 'string' && payload.detail.trim()) {
      return payload.detail;
    }
    if (payload && typeof payload.error === 'string' && payload.error.trim()) {
      return payload.error;
    }
  } catch {
    // ignore non-JSON error payloads
  }
  return `${fallback} (HTTP ${response.status})`;
}

async function runResearch(ticker, cutoff, question) {
  const tracker = document.getElementById('job-tracker');
  const submit = document.getElementById('btn-start-research');
  const dismiss = document.getElementById('btn-dismiss-tracker');
  let failed = false;
  appState.trackerError = false;
  appState.trackerDismissed = false;
  appState.lastResearchStage = 'checking';
  tracker.hidden = false;
  tracker.classList.remove('error');
  if (dismiss) dismiss.hidden = true;
  submit.disabled = true;
  setTracker('Preparing research', 'Checking indexed filings…', 'checking');
  try {
    const response = await apiFetch('/research', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        ticker,
        question,
        as_of: cutoff ? new Date(`${cutoff}T23:59:59Z`).toISOString() : null,
      }),
    });
    if (!response.ok) throw new Error(await extractErrorMessage(response, 'Research request failed'));
    const job = await response.json();
    await pollResearch(job.job_id);
    if (appState.activeView !== 'overview') {
      switchView('overview');
    } else {
      triggerRenderPass(document.getElementById('view-overview'), 'LIVE READOUT');
    }
    stampElement(document.getElementById('readout-mode-badge'));
  } catch (err) {
    failed = true;
    appState.trackerError = true;
    tracker.classList.add('error');
    if (dismiss) dismiss.hidden = false;
    const message =
      err instanceof Error && err.message && err.message !== 'Failed to fetch'
        ? err.message
        : 'Could not reach the backend server. Check that the service is running and try again.';
    setTracker('Research failed', message, appState.lastResearchStage || 'checking', 'error');
    syncTrackerVisibility();
  } finally {
    if (!failed) tracker.hidden = true;
    submit.disabled = false;
  }
}

async function pollResearch(jobId) {
  const started = Date.now();
  for (let attempt = 0; attempt < 260; attempt += 1) {
    await new Promise((resolve) => setTimeout(resolve, 900));
    const response = await apiFetch(`/research/${jobId}`);
    if (!response.ok) throw new Error(await extractErrorMessage(response, 'Research failed'));
    const data = await response.json();
    const elapsed = Math.round((Date.now() - started) / 1000);
    if (data.status === 'error') {
      throw new Error(data.error || data.detail || 'Research failed');
    }
    if (data.status === 'running' || data.status === 'queued') {
      const title = `${formatStageLabel(data.stage, 'Researching')} (${elapsed}s)`;
      const msg = data.message || 'Retrieving documents and comparing evidence…';
      setTracker(title, msg, data.stage || 'checking');
      continue;
    }
    if (data.report_markdown) {
      appState.currentResearch = data;
      appState.signals = data.signals || [];
      appState.isSample = false;
      renderAll();
      return;
    }
  }
  throw new Error('Research timed out');
}

function setTracker(title, copy, stageKey = 'checking', state = 'running') {
  if (state === 'running' && stageKey && stageKey !== 'error' && stageKey !== 'queued') {
    appState.lastResearchStage = stageKey;
  }
  document.getElementById('tracker-status-label').textContent = title;
  document.getElementById('tracker-subtext').textContent = copy;
  updatePipelinePlotter(document.getElementById('research-plotter'), 'research', stageKey, state);
}

function renderAll() {
  renderOverview();
  renderSignals();
  renderValidation();
  document.getElementById('nav-signals-count').textContent = appState.signals.length;
}

function renderOverview() {
  const research = appState.currentResearch;
  if (!research) return;
  const analysis = research.analysis || {};
  const ticker = research.ticker || 'Company';
  const date = research.as_of ? research.as_of.slice(0, 10) : '—';
  const signals = research.signals || appState.signals;
  const confidence = research.confidence ?? average(signals.map((signal) => signal.confidence));
  const tone = analysis.management_tone ?? 0;

  const badge = document.getElementById('readout-mode-badge');
  if (badge) {
    badge.textContent = appState.isSample ? 'Sample preview' : 'Live readout';
    badge.className = `mode-badge ${appState.isSample ? 'sample' : 'live'}`;
  }
  const sourceNote = document.getElementById('source-note');
  if (sourceNote) {
    sourceNote.textContent = appState.isSample ? 'Synthetic demo · 2024-08-01' : 'Indexed filings + AI';
  }

  document.getElementById('research-heading').textContent = `${ticker} research`;
  document.getElementById('report-meta-ticker').textContent = ticker;
  document.getElementById('report-meta-date').textContent = `As of ${date}`;
  document.getElementById('thesis-title').textContent = shortTitle(research.question || 'Research conclusion');
  document.getElementById('thesis-summary').textContent = summaryFromResearch(research);
  renderConfidenceGauge(document.getElementById('confidence-gauge-slot'), confidence);
  animateNumberCountUp(
    document.getElementById('avg-confidence-val'),
    confidence ? Math.round(confidence * 100) : null,
    { suffix: '%' },
  );
  document.getElementById('confidence-context').textContent = signals.length < 3 ? 'Early read' : 'Evidence-weighted read';
  animateNumberCountUp(document.getElementById('findings-count'), analysis.findings?.length ?? 0);
  animateNumberCountUp(document.getElementById('signals-generated-count'), signals.length);
  document.getElementById('management-tone-val').textContent = toneLabel(tone);
  renderToneMeter(document.getElementById('tone-meter-slot'), tone);
  document.getElementById('report-markdown-container').innerHTML = renderMarkdown(
    research.report_markdown || 'No report available yet.',
  );
  renderFindings(analysis.findings || []);
  renderTrail(research.trail);
  bindEvidenceInteractions(document.getElementById('view-overview'));
}

function renderFindings(findings) {
  const container = document.getElementById('findings-list');
  if (!findings.length) {
    container.innerHTML = '<p class="empty-state">No findings yet.</p>';
    return;
  }
  container.innerHTML = findings
    .map((finding) => {
      const evidence = (finding.evidence || []).map(renderEvidence).join('');
      const sign = finding.magnitude > 0 ? '+' : '';
      return `<article class="finding-item"><div class="finding-top"><span class="finding-category ${escapeHtml(finding.category || '')}">${escapeHtml(finding.category || 'finding')}</span><span class="finding-magnitude">${sign}${Number(finding.magnitude || 0).toFixed(2)}</span></div><div class="finding-statement">${escapeHtml(finding.statement || '')}</div>${evidence ? `<details class="evidence-details"><summary>Read ${finding.evidence.length === 1 ? 'evidence' : `${finding.evidence.length} quotes`}</summary>${evidence}</details>` : ''}</article>`;
    })
    .join('');
}

function renderSignals() {
  const container = document.getElementById('signals-grid');
  if (!container) return;
  const direction = document.getElementById('filter-direction')?.value || 'ALL';
  const minimum = Number(document.getElementById('filter-confidence')?.value || 0) / 100;
  const filtered = appState.signals.filter(
    (signal) =>
      (direction === 'ALL' || signal.direction === direction.toLowerCase()) &&
      (signal.calibrated_confidence ?? signal.confidence ?? 0) >= minimum,
  );
  document.getElementById('signal-summary').textContent =
    `${filtered.length} of ${appState.signals.length} hypotheses shown · evidence stays attached`;
  if (!filtered.length) {
    container.innerHTML = createEmptyIllustrationHtml(
      'signals',
      'No signals match these filters',
      'Try lowering the minimum confidence slider or switching the direction filter back to all directions.',
    );
    return;
  }
  container.innerHTML = filtered
    .map((signal) => {
      const dir = (signal.direction || 'neutral').toLowerCase();
      const rawConf = Math.max(0, Math.min(1, signal.confidence ?? 0));
      const confidence = Math.max(0, Math.min(1, signal.calibrated_confidence ?? rawConf));
      const hasCalibratedDiff = signal.calibrated_confidence != null && Math.abs(confidence - rawConf) > 0.005;
      const confLabel = hasCalibratedDiff
        ? `${Math.round(confidence * 100)}% <span class="raw-conf-note">(raw ${Math.round(rawConf * 100)}%)</span>`
        : `${Math.round(confidence * 100)}%`;
      const dualTicks = hasCalibratedDiff
        ? `<span class="confidence-tick" style="left:${(confidence * 100).toFixed(1)}%" title="Calibrated: ${Math.round(confidence * 100)}%"></span><span class="confidence-tick confidence-tick--raw" style="left:${(rawConf * 100).toFixed(1)}%" title="Raw: ${Math.round(rawConf * 100)}%"></span>`
        : `<span class="confidence-tick" style="left:${(confidence * 100).toFixed(1)}%" title="Confidence: ${Math.round(confidence * 100)}%"></span>`;
      const tickLegend = hasCalibratedDiff
        ? `<div class="confidence-tick-legend"><span>solid tick = calibrated (${Math.round(confidence * 100)}%)</span><span>dashed tick = raw (${Math.round(rawConf * 100)}%)</span></div>`
        : '';
      const evidence = (signal.evidence || []).map(renderEvidence).join('');
      return `<article class="signal-card"><div class="signal-card-header"><div><span class="signal-ticker">${escapeHtml(signal.ticker || '—')}</span><span class="direction-badge ${dir}">${escapeHtml(dir)}</span></div><span class="signal-type">${formatLabel(signal.signal_type)}</span></div><div class="confidence-row"><span>${hasCalibratedDiff ? 'Calibrated confidence' : 'Confidence'}</span><strong>${confLabel}</strong></div><div class="confidence-track"><div class="confidence-fill ${dir}" style="width:${(confidence * 100).toFixed(1)}%"></div>${dualTicks}</div>${tickLegend}<div class="signal-rationale">${escapeHtml(signal.rationale || 'No rationale provided.')}</div><div class="signal-card-footer"><span>${createHorizonPillHtml(signal.horizon_days || 21)} · ${signal.generated_at ? escapeHtml(signal.generated_at.slice(0, 10)) : '—'}</span>${evidence ? `<details><summary>Read ${signal.evidence.length === 1 ? 'evidence' : `${signal.evidence.length} quotes`}</summary>${evidence}</details>` : ''}</div></article>`;
    })
    .join('');
  bindEvidenceInteractions(container);
}

function renderValidation() {
  const report = appState.backtest || {};
  const n = report.n_signals || 0;
  const reliable = n >= 30;
  const banner = document.getElementById('validation-status');
  banner.className = `validation-banner ${reliable ? 'good' : ''}`;
  document.getElementById('validation-title').textContent = reliable
    ? 'Enough observations for a first read'
    : 'Not enough observations for a conclusion';
  document.getElementById('validation-copy').textContent = reliable
    ? `${n} realized signals are available. Keep testing out of sample before relying on the result.`
    : `${n} realized signals are available. Treat these metrics as directional only; aim for at least 30 out-of-sample signals.`;
  renderSampleSizeGauge(document.getElementById('sample-size-gauge-slot'), n, 30);
  updateValidationWireframe(n, 30);
  animateNumberCountUp(document.getElementById('metric-hit-rate'), n ? (report.hit_rate || 0) * 100 : null, {
    decimals: 1,
    suffix: '%',
  });
  document.getElementById('metric-hit-sub').textContent = n ? `${Math.round((report.hit_rate || 0) * n)} of ${n} signals` : 'No observations';
  document.getElementById('metric-mean-excess').textContent = n ? formatPercent(report.mean_return) : '—';
  document.getElementById('metric-ic').textContent = n ? formatNumber(report.information_coefficient, 3) : '—';
  document.getElementById('metric-sharpe').textContent = n ? formatNumber(report.sharpe, 2) : '—';
  const buckets = Object.entries(report.confidence_buckets || {});
  renderCalibrationChart(document.getElementById('calibration-chart-container'), buckets);
  const outcomes = report.outcomes || [];
  renderOutcomesDotPlot(document.getElementById('outcomes-list'), outcomes);
  renderModelCard(document.getElementById('model-card-container'), appState.modelCard || SAMPLE_DATA.modelCard || null, {
    isOfflineFallback: appState.modelCard ? appState.modelCardOffline : true,
  });
}

function renderTrail(trail) {
  const steps = trail?.steps || [];
  document.getElementById('trail-steps-count').textContent = steps.length;
  document.getElementById('trail-tokens-count').textContent = (trail?.total_tokens || 0).toLocaleString();
  renderTrailNodeMap(document.getElementById('timeline-container'), steps);
}

function renderEvidence(evidence) {
  const rawQuote = String(evidence.quote || '');
  const chunkId = evidence.chunk_id ? String(evidence.chunk_id) : '';
  const avail = evidence.as_of ? `Available ${escapeHtml(evidence.as_of.slice(0, 10))}` : 'Source date unavailable';
  const chunkPill = chunkId
    ? `<button type="button" class="chunk-pill" data-chunk-id="${escapeHtml(chunkId)}" title="Highlight linked quotes">${escapeHtml(chunkId)}</button>`
    : '';
  return `<blockquote class="evidence-quote" data-raw-quote="${escapeHtml(rawQuote)}"><button type="button" class="quote-copy-btn" aria-label="Copy quote" title="Copy quote">⧉</button>“${escapeHtml(rawQuote)}”<span class="evidence-meta"><span>${avail}</span>${chunkPill}</span></blockquote>`;
}

function summaryFromResearch(research) {
  const notes = research.analysis?.notes;
  if (notes) return notes;
  const report = research.report_markdown || '';
  const conclusion = report.split(/### Conclusion/i)[1] || report.split(/## Conclusion/i)[1];
  return conclusion ? conclusion.replace(/[*#]/g, '').trim().split('\n')[0] : 'The evidence-backed readout is ready for review.';
}

function shortTitle(question) {
  return question.length > 92 ? `${question.slice(0, 89)}…` : question;
}

function toneLabel(value) {
  const tone = Number(value || 0);
  return `${tone > 0 ? '+' : ''}${tone.toFixed(2)} ${tone > 0.15 ? 'bullish' : tone < -0.15 ? 'bearish' : 'neutral'}`;
}

function average(values) {
  return values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : 0;
}

function formatPercent(value) {
  const number = Number(value || 0) * 100;
  return `${number > 0 ? '+' : ''}${number.toFixed(2)}%`;
}

function formatNumber(value, digits) {
  const number = Number(value || 0);
  return `${number > 0 ? '+' : ''}${number.toFixed(digits)}`;
}

function formatLabel(value) {
  return String(value || 'signal')
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;');
}

function formatInlineMarkdown(escaped) {
  return escaped
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/\*(.+?)\*/g, '<em>$1</em>')
    .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
}

function renderMarkdown(markdown) {
  const lines = escapeHtml(markdown || '').replace(/\r\n/g, '\n').split('\n');
  const out = [];
  let inUl = false;
  let inOl = false;
  let paragraph = [];

  const flushParagraph = () => {
    if (paragraph.length) {
      out.push(`<p>${formatInlineMarkdown(paragraph.join('<br />'))}</p>`);
      paragraph = [];
    }
  };
  const closeLists = () => {
    if (inUl) {
      out.push('</ul>');
      inUl = false;
    }
    if (inOl) {
      out.push('</ol>');
      inOl = false;
    }
  };

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) {
      flushParagraph();
      closeLists();
      continue;
    }
    if (line.startsWith('### ')) {
      flushParagraph();
      closeLists();
      out.push(`<h3>${formatInlineMarkdown(line.slice(4))}</h3>`);
    } else if (line.startsWith('## ')) {
      flushParagraph();
      closeLists();
      out.push(`<h2>${formatInlineMarkdown(line.slice(3))}</h2>`);
    } else if (line.startsWith('# ')) {
      flushParagraph();
      closeLists();
      out.push(`<h1>${formatInlineMarkdown(line.slice(2))}</h1>`);
    } else if (/^[-*]\s+/.test(line)) {
      flushParagraph();
      if (inOl) {
        out.push('</ol>');
        inOl = false;
      }
      if (!inUl) {
        out.push('<ul>');
        inUl = true;
      }
      out.push(`<li>${formatInlineMarkdown(line.replace(/^[-*]\s+/, ''))}</li>`);
    } else if (/^\d+\.\s+/.test(line)) {
      flushParagraph();
      if (inUl) {
        out.push('</ul>');
        inUl = false;
      }
      if (!inOl) {
        out.push('<ol>');
        inOl = true;
      }
      out.push(`<li>${formatInlineMarkdown(line.replace(/^\d+\.\s+/, ''))}</li>`);
    } else if (/^---+$/.test(line)) {
      flushParagraph();
      closeLists();
      out.push('<hr />');
    } else {
      closeLists();
      paragraph.push(line);
    }
  }
  flushParagraph();
  closeLists();
  return out.join('');
}
