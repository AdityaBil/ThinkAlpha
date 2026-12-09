import { SAMPLE_DATA } from './components/sampleData.js';

const appState = { currentResearch: null, signals: [], backtest: null, isLiveBackend: false };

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
  bindNavigation(); bindLanding(); bindResearchForm(); bindExamples(); bindSignalFilters(); bindIngestion();
  document.getElementById('btn-seed-sample')?.addEventListener('click', () => loadSampleData(true));
  await checkBackendStatus(); await loadSampleData();
});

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
  document.querySelectorAll('.view-tab').forEach((button) => {
    const isActive = button.dataset.view === view;
    button.classList.toggle('active', isActive);
    button.setAttribute('aria-pressed', String(isActive));
  });
  document.querySelectorAll('[data-view-panel]').forEach((panel) => {
    const isMatch = panel.dataset.viewPanel === view;
    panel.hidden = !isMatch;
    panel.classList.toggle('active', isMatch);
  });
  const workspace = document.getElementById('workspace');
  if (workspace) {
    const rect = workspace.getBoundingClientRect();
    if (rect.top > window.innerHeight * 0.65) {
      workspace.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  }
}

function bindResearchForm() { document.getElementById('research-form')?.addEventListener('submit', async (event) => { event.preventDefault(); const ticker = document.getElementById('research-ticker').value.trim().toUpperCase(); const cutoff = document.getElementById('research-cutoff').value; const question = document.getElementById('research-question').value.trim(); await runResearch(ticker, cutoff, question); }); }
function bindExamples() { document.querySelectorAll('.example-link').forEach((button) => button.addEventListener('click', () => { document.getElementById('research-ticker').value = button.dataset.ticker || ''; document.getElementById('research-cutoff').value = button.dataset.cutoff || ''; document.getElementById('research-question').value = button.dataset.q || ''; document.getElementById('research-question').focus(); })); }
function bindSignalFilters() { document.getElementById('filter-direction')?.addEventListener('change', renderSignals); document.getElementById('filter-confidence')?.addEventListener('input', (event) => { document.getElementById('filter-confidence-val').textContent = `${event.target.value}%`; renderSignals(); }); }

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

function bindIngestion() {
  const dialog = document.getElementById('ingest-dialog');
  const closeBtn = document.getElementById('btn-close-ingest');
  const cancelBtn = document.getElementById('btn-cancel-ingest');
  const openBtn = document.getElementById('btn-open-ingest');
  const form = document.getElementById('ingest-form');
  const ingestTicker = document.getElementById('ingest-ticker');
  const ingestCik = document.getElementById('ingest-cik');

  const closeDialog = () => {
    dialog?.close();
  };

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
    if (banner) {
      banner.hidden = true;
      banner.classList.remove('error');
    }
    const currentTicker = document.getElementById('research-ticker')?.value?.trim()?.toUpperCase();
    if (currentTicker && ingestTicker) {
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
    banner.hidden = true;
    banner.classList.remove('error');
    button.disabled = true;
    button.textContent = 'Fetching…';
    try {
      const response = await apiFetch('/ingest/sec', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          cik: document.getElementById('ingest-cik').value.trim(),
          ticker: document.getElementById('ingest-ticker').value.trim().toUpperCase(),
          limit: Number(document.getElementById('ingest-limit').value),
          forms: ['10-K', '10-Q'],
          build_graph: document.getElementById('ingest-graph').checked,
        }),
      });
      if (!response.ok) {
        throw new Error(
          await extractErrorMessage(response, 'Could not fetch filings. Check your SEC user agent and backend connection.'),
        );
      }
      const data = await response.json();
      banner.textContent = `Fetched ${data.chunks_indexed} chunks and ${data.graph_edges} relationships${data.source ? ` (${data.source})` : ''}.`;
      checkBackendStatus();
    } catch (err) {
      banner.classList.add('error');
      const fallback = 'Could not fetch filings. Check your SEC user agent and backend connection.';
      banner.textContent = err instanceof Error && err.message && err.message !== 'Failed to fetch' ? err.message : fallback;
    } finally {
      banner.hidden = false;
      button.disabled = false;
      button.textContent = 'Fetch filings';
    }
  });
}

async function checkBackendStatus() { try { const response = await fetch('/health'); appState.isLiveBackend = response.ok; } catch { appState.isLiveBackend = false; } const dot = document.getElementById('status-ping'); const text = document.getElementById('status-text'); dot.className = `status-dot ${appState.isLiveBackend ? 'live' : 'error'}`; text.textContent = appState.isLiveBackend ? 'Backend online' : 'Demo mode'; }

async function loadSampleData(showFeedback = false) {
  let data = null; if (appState.isLiveBackend) { try { const response = await fetch('/demo/sample'); if (response.ok) data = await response.json(); } catch { /* use local fallback */ } }
  if (!data) data = SAMPLE_DATA; appState.currentResearch = data.research; appState.signals = data.signals || data.research?.signals || []; appState.backtest = data.backtest; renderAll();
  if (showFeedback) { const button = document.getElementById('btn-seed-sample'); const original = button.textContent; button.textContent = 'Loaded'; setTimeout(() => { button.textContent = original; }, 1400); }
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
  let failed = false;
  tracker.hidden = false;
  tracker.classList.remove('error');
  submit.disabled = true;
  setTracker('Preparing research', 'Collecting point-in-time evidence…');
  try {
    const response = await apiFetch('/research', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ticker, question, as_of: cutoff ? new Date(`${cutoff}T16:45:00Z`).toISOString() : null }),
    });
    if (!response.ok) throw new Error(await extractErrorMessage(response, 'Research request failed'));
    const job = await response.json();
    await pollResearch(job.job_id);
  } catch (err) {
    failed = true;
    tracker.classList.add('error');
    const message = err instanceof Error && err.message && err.message !== 'Failed to fetch'
      ? err.message
      : 'Could not reach the backend server. Check that the service is running and try again.';
    setTracker('Research failed', message);
  } finally {
    if (!failed) tracker.hidden = true;
    submit.disabled = false;
  }
}

async function pollResearch(jobId) {
  for (let attempt = 0; attempt < 165; attempt += 1) {
    await new Promise((resolve) => setTimeout(resolve, 900));
    const response = await apiFetch(`/research/${jobId}`);
    if (!response.ok) throw new Error(await extractErrorMessage(response, 'Research failed'));
    const data = await response.json();
    if (data.status === 'running') {
      const elapsed = Math.round(((attempt + 1) * 900) / 1000);
      setTracker('Researching', `Retrieving documents and comparing evidence… (${elapsed}s)`);
    }
    if (data.status === 'error') throw new Error(data.error || 'Research failed');
    if (data.report_markdown) {
      appState.currentResearch = data;
      appState.signals = data.signals || [];
      renderAll();
      return;
    }
  }
  throw new Error('Research timed out');
}
function setTracker(title, copy) { document.getElementById('tracker-status-label').textContent = title; document.getElementById('tracker-subtext').textContent = copy; }

function renderAll() { renderOverview(); renderSignals(); renderValidation(); document.getElementById('nav-signals-count').textContent = appState.signals.length; }
function renderOverview() { const research = appState.currentResearch; if (!research) return; const analysis = research.analysis || {}; const ticker = research.ticker || 'Company'; const date = research.as_of ? research.as_of.slice(0, 10) : '—'; const signals = research.signals || appState.signals; const confidence = research.confidence ?? average(signals.map((signal) => signal.confidence)); const tone = analysis.management_tone ?? 0; document.getElementById('research-heading').textContent = `${ticker} research`; document.getElementById('report-meta-ticker').textContent = ticker; document.getElementById('report-meta-date').textContent = `As of ${date}`; document.getElementById('thesis-title').textContent = shortTitle(research.question || 'Research conclusion'); document.getElementById('thesis-summary').textContent = summaryFromResearch(research); document.getElementById('avg-confidence-val').textContent = confidence ? `${Math.round(confidence * 100)}%` : '—'; document.getElementById('confidence-context').textContent = signals.length < 3 ? 'Early read' : 'Evidence-weighted read'; document.getElementById('findings-count').textContent = analysis.findings?.length ?? 0; document.getElementById('signals-generated-count').textContent = signals.length; document.getElementById('management-tone-val').textContent = toneLabel(tone); document.getElementById('report-markdown-container').innerHTML = renderMarkdown(research.report_markdown || 'No report available yet.'); renderFindings(analysis.findings || []); renderTrail(research.trail); }

function renderFindings(findings) { const container = document.getElementById('findings-list'); if (!findings.length) { container.innerHTML = '<p class="empty-state">No findings yet.</p>'; return; } container.innerHTML = findings.map((finding) => { const evidence = (finding.evidence || []).map(renderEvidence).join(''); const sign = finding.magnitude > 0 ? '+' : ''; return `<article class="finding-item"><div class="finding-top"><span class="finding-category ${escapeHtml(finding.category || '')}">${escapeHtml(finding.category || 'finding')}</span><span class="finding-magnitude">${sign}${Number(finding.magnitude || 0).toFixed(2)}</span></div><div class="finding-statement">${escapeHtml(finding.statement || '')}</div>${evidence ? `<details class="evidence-details"><summary>Read ${finding.evidence.length === 1 ? 'evidence' : `${finding.evidence.length} quotes`}</summary>${evidence}</details>` : ''}</article>`; }).join(''); }

function renderSignals() { const container = document.getElementById('signals-grid'); if (!container) return; const direction = document.getElementById('filter-direction')?.value || 'ALL'; const minimum = Number(document.getElementById('filter-confidence')?.value || 0) / 100; const filtered = appState.signals.filter((signal) => (direction === 'ALL' || signal.direction === direction.toLowerCase()) && (signal.calibrated_confidence ?? signal.confidence ?? 0) >= minimum); document.getElementById('signal-summary').textContent = `${filtered.length} of ${appState.signals.length} hypotheses shown · evidence stays attached`; if (!filtered.length) { container.innerHTML = '<div class="paper-card empty-state">No signals match these filters.</div>'; return; } container.innerHTML = filtered.map((signal) => { const dir = (signal.direction || 'neutral').toLowerCase(); const confidence = signal.calibrated_confidence ?? signal.confidence ?? 0; const evidence = (signal.evidence || []).map(renderEvidence).join(''); return `<article class="signal-card"><div class="signal-card-header"><div><span class="signal-ticker">${escapeHtml(signal.ticker || '—')}</span><span class="direction-badge ${dir}">${escapeHtml(dir)}</span></div><span class="signal-type">${formatLabel(signal.signal_type)}</span></div><div class="confidence-row"><span>Confidence</span><strong>${Math.round(confidence * 100)}%</strong></div><div class="confidence-track"><div class="confidence-fill" style="width:${Math.max(0, Math.min(100, confidence * 100))}%"></div></div><div class="signal-rationale">${escapeHtml(signal.rationale || 'No rationale provided.')}</div><div class="signal-card-footer"><span>${signal.horizon_days || 21}-day horizon · ${signal.generated_at ? signal.generated_at.slice(0, 10) : '—'}</span>${evidence ? `<details><summary>Read ${signal.evidence.length === 1 ? 'evidence' : `${signal.evidence.length} quotes`}</summary>${evidence}</details>` : ''}</div></article>`; }).join(''); }

function renderValidation() { const report = appState.backtest || {}; const n = report.n_signals || 0; const reliable = n >= 30; const banner = document.getElementById('validation-status'); banner.className = `validation-banner ${reliable ? 'good' : ''}`; document.getElementById('validation-title').textContent = reliable ? 'Enough observations for a first read' : 'Not enough observations for a conclusion'; document.getElementById('validation-copy').textContent = reliable ? `${n} realized signals are available. Keep testing out of sample before relying on the result.` : `${n} realized signals are available. Treat these metrics as directional only; aim for at least 30 out-of-sample signals.`; document.getElementById('metric-hit-rate').textContent = n ? `${((report.hit_rate || 0) * 100).toFixed(1)}%` : '—'; document.getElementById('metric-hit-sub').textContent = n ? `${Math.round((report.hit_rate || 0) * n)} of ${n} signals` : 'No observations'; document.getElementById('metric-mean-excess').textContent = n ? formatPercent(report.mean_return) : '—'; document.getElementById('metric-ic').textContent = n ? formatNumber(report.information_coefficient, 3) : '—'; document.getElementById('metric-sharpe').textContent = n ? formatNumber(report.sharpe, 2) : '—'; const buckets = Object.entries(report.confidence_buckets || {}); document.getElementById('calibration-chart-container').innerHTML = buckets.length ? buckets.map(([label, value]) => `<div class="calibration-row"><span>${escapeHtml(label)}</span><div class="calibration-track"><div class="calibration-fill ${value < 0 ? 'negative' : ''}" style="width:${Math.min(100, Math.max(8, Math.abs(value) * 100 * 12))}%"></div></div><strong class="calibration-return ${value < 0 ? 'negative' : 'positive'}">${formatPercent(value)}</strong></div>`).join('') : '<p class="empty-state">No calibration buckets available.</p>'; const outcomes = report.outcomes || []; document.getElementById('outcomes-list').innerHTML = outcomes.length ? outcomes.map((outcome) => `<div class="outcome-row"><strong>${escapeHtml(outcome.signal_id || 'Signal')}</strong><span>${formatPercent(outcome.excess_return ?? outcome.raw_return)}</span><b class="${outcome.hit ? 'positive' : 'negative'}">${outcome.hit ? 'Hit' : 'Miss'}</b></div>`).join('') : '<p class="empty-state">No realized outcomes available.</p>'; }

function renderTrail(trail) { const steps = trail?.steps || []; document.getElementById('trail-steps-count').textContent = steps.length; document.getElementById('trail-tokens-count').textContent = (trail?.total_tokens || 0).toLocaleString(); document.getElementById('timeline-container').innerHTML = steps.length ? steps.map((step) => `<div class="timeline-step"><strong>${escapeHtml(step.kind || 'step')}</strong><p>${escapeHtml(step.thought || '')}</p></div>`).join('') : '<p class="empty-state">No reasoning trail available.</p>'; }
function renderEvidence(evidence) { return `<blockquote class="evidence-quote">“${escapeHtml(evidence.quote || '')}”<span class="evidence-meta">${evidence.as_of ? `Available ${evidence.as_of.slice(0, 10)}` : 'Source date unavailable'}</span></blockquote>`; }
function summaryFromResearch(research) { const notes = research.analysis?.notes; if (notes) return notes; const report = research.report_markdown || ''; const conclusion = report.split(/### Conclusion/i)[1] || report.split(/## Conclusion/i)[1]; return conclusion ? conclusion.replace(/[*#]/g, '').trim().split('\n')[0] : 'The evidence-backed readout is ready for review.'; }
function shortTitle(question) { return question.length > 92 ? `${question.slice(0, 89)}…` : question; }
function toneLabel(value) { const tone = Number(value || 0); return `${tone > 0 ? '+' : ''}${tone.toFixed(2)} ${tone > .15 ? 'bullish' : tone < -.15 ? 'bearish' : 'neutral'}`; }
function average(values) { return values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : 0; }
function formatPercent(value) { const number = Number(value || 0) * 100; return `${number > 0 ? '+' : ''}${number.toFixed(2)}%`; }
function formatNumber(value, digits) { const number = Number(value || 0); return `${number > 0 ? '+' : ''}${number.toFixed(digits)}`; }
function formatLabel(value) { return String(value || 'signal').replace(/_/g, ' ').replace(/\b\w/g, (letter) => letter.toUpperCase()); }
function escapeHtml(value) { return String(value).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&#039;'); }
function renderMarkdown(markdown) { const safe = escapeHtml(markdown); return safe.replace(/^### (.*)$/gim, '<h3>$1</h3>').replace(/^## (.*)$/gim, '<h2>$1</h2>').replace(/^# (.*)$/gim, '<h1>$1</h1>').replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>').replace(/^- (.*)$/gim, '<li>$1</li>').split(/\n\n+/).map((block) => block.startsWith('<li>') ? `<ul>${block}</ul>` : block).join(''); }
