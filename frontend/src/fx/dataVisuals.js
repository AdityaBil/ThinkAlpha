/**
 * ThinkAlpha — Interactive Data Visualizations & Zine Micro-Components
 * Built strictly from real fields already in appState / SAMPLE_DATA.
 * All dynamic text is escaped safely via escapeHtml() to prevent XSS.
 */

import { isReducedMotion, getPrefs } from './fxControls.js';

export function escapeHtml(value) {
  return String(value ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;');
}

function formatPct(value) {
  const number = Number(value || 0) * 100;
  return `${number > 0 ? '+' : ''}${number.toFixed(2)}%`;
}

/**
 * Animated SVG semi-circular Signal Confidence Gauge with tick marks & tier label.
 */
export function renderConfidenceGauge(slotEl, confidence) {
  if (!slotEl) return;
  const pct = confidence == null || Number.isNaN(confidence) ? null : Math.max(0, Math.min(1, Number(confidence)));
  const arcLen = 132;
  const dashOffset = pct == null ? arcLen : arcLen * (1 - pct);
  const stroke = pct == null ? '#6f786f' : pct >= 0.65 ? '#9be8ba' : pct >= 0.45 ? '#e8c95e' : '#ef7456';
  const tier = pct == null ? 'Pending' : pct >= 0.65 ? 'Strong' : pct >= 0.45 ? 'Moderate' : 'Low';
  const tierCls = pct == null ? '' : pct >= 0.65 ? 'strong' : pct >= 0.45 ? 'moderate' : 'low';

  slotEl.innerHTML = `
    <svg class="confidence-gauge-svg" viewBox="0 0 112 64" aria-hidden="true">
      <path d="M 14 54 A 42 42 0 0 1 98 54" fill="none" stroke="rgba(255,255,255,0.14)" stroke-width="1.2" stroke-dasharray="2 3" />
      <path d="M 14 54 A 42 42 0 0 1 98 54" fill="none" stroke="rgba(255,255,255,0.18)" stroke-width="7" stroke-linecap="butt" />
      <path class="gauge-arc-fill" d="M 14 54 A 42 42 0 0 1 98 54" fill="none" stroke="${stroke}" stroke-width="7" stroke-dasharray="${arcLen}" stroke-dashoffset="${dashOffset.toFixed(1)}" />
      <line x1="14" y1="54" x2="10" y2="54" stroke="rgba(255,255,255,0.35)" stroke-width="1" />
      <line x1="56" y1="12" x2="56" y2="7" stroke="rgba(255,255,255,0.35)" stroke-width="1" />
      <line x1="98" y1="54" x2="102" y2="54" stroke="rgba(255,255,255,0.35)" stroke-width="1" />
      <circle cx="56" cy="54" r="3" fill="${stroke}" />
    </svg>
    <span class="confidence-tier-tag ${tierCls}">${tier}</span>
  `;
}

/**
 * Diverging Management Tone meter (-1.0 Bearish ← 0 → +1.0 Bullish).
 */
export function renderToneMeter(slotEl, toneValue) {
  if (!slotEl) return;
  const clamped = Math.max(-1, Math.min(1, Number(toneValue || 0)));
  const leftPct = ((clamped + 1) / 2) * 100;
  slotEl.innerHTML = `
    <div class="tone-meter" aria-hidden="true">
      <div class="tone-meter-track">
        <span class="tone-meter-zero"></span>
        <span class="tone-meter-needle" style="left:${leftPct.toFixed(1)}%"></span>
      </div>
      <div class="tone-meter-scale">
        <span>-1.0 Bear</span>
        <span>0</span>
        <span>+1.0 Bull</span>
      </div>
    </div>
  `;
}

/**
 * Smooth ease-out count-up animation for numeric KPI readouts.
 */
export function animateNumberCountUp(el, targetNum, { decimals = 0, prefix = '', suffix = '', fallback = '—' } = {}) {
  if (!el) return;
  if (targetNum == null || Number.isNaN(Number(targetNum))) {
    el.textContent = fallback;
    return;
  }
  const end = Number(targetNum);
  const format = (val) => `${prefix}${val.toFixed(decimals)}${suffix}`;

  if (isReducedMotion() || getPrefs().calm) {
    el.textContent = format(end);
    return;
  }
  const duration = 520;
  const start = performance.now();
  const from = 0;

  const tick = (now) => {
    const p = Math.min(1, (now - start) / duration);
    const eased = 1 - Math.pow(1 - p, 3);
    el.textContent = format(from + (end - from) * eased);
    if (p < 1) window.requestAnimationFrame(tick);
    else el.textContent = format(end);
  };
  window.requestAnimationFrame(tick);
}

/**
 * Plain-English legend row for the Signals tab.
 */
export function renderSignalLegend(el) {
  if (!el || el.dataset.ready === 'true') return;
  el.dataset.ready = 'true';
  el.innerHTML = `
    <span class="legend-chip"><span class="legend-dot long"></span><strong>LONG</strong> = upside thesis</span>
    <span class="legend-chip"><span class="legend-dot short"></span><strong>SHORT</strong> = downside risk</span>
    <span class="legend-chip"><span class="legend-dot neutral"></span><strong>NEUTRAL</strong> = watch / mixed</span>
  `;
}

/**
 * Compact SVG horizon timeline pill (e.g., 14d / 21d / 45d against 60d max).
 */
export function createHorizonPillHtml(days = 21) {
  const d = Math.max(1, Number(days || 21));
  const pos = Math.max(4, Math.min(40, (d / 60) * 40 + 2));
  return `
    <span class="horizon-pill" title="Expected thesis horizon: ${escapeHtml(d)} days">
      <svg viewBox="0 0 44 8" aria-hidden="true">
        <line x1="2" y1="4" x2="42" y2="4" stroke="rgba(23,32,25,0.22)" stroke-width="2" stroke-dasharray="2 2" />
        <line x1="2" y1="4" x2="${pos.toFixed(1)}" y2="4" stroke="#557261" stroke-width="2.4" />
        <circle cx="2" cy="4" r="2" fill="#172019" />
        <circle cx="${pos.toFixed(1)}" cy="4" r="2.6" fill="#e8c95e" stroke="#172019" stroke-width="1" />
      </svg>
      <span>${escapeHtml(d)}d horizon</span>
    </span>
  `;
}

/**
 * Sample Size Gauge (e.g. 3 / 30 signals toward statistical reliability).
 */
export function renderSampleSizeGauge(slotEl, n = 0, target = 30) {
  if (!slotEl) return;
  const count = Math.max(0, Number(n || 0));
  const pct = Math.min(100, (count / Math.max(1, target)) * 100);
  slotEl.innerHTML = `
    <div class="sample-gauge-wrap">
      <div class="sample-gauge-head">
        <span>Sample reliability meter</span>
        <span>${escapeHtml(count)} / ${escapeHtml(target)} signals (${pct.toFixed(0)}%)</span>
      </div>
      <div class="sample-gauge-track" role="progressbar" aria-valuenow="${count}" aria-valuemin="0" aria-valuemax="${target}" aria-label="Validation sample size progress">
        <div class="sample-gauge-fill" style="width:${pct.toFixed(1)}%"></div>
      </div>
    </div>
  `;
}

/**
 * Animated wireframe-grid SVG bar/lollipop calibration chart with labeled axes,
 * dashed zero baseline, hover tooltip, and plain-English takeaway caption.
 */
export function renderCalibrationChart(containerEl, bucketsEntries) {
  if (!containerEl) return;
  if (!bucketsEntries.length) {
    containerEl.innerHTML = createEmptyIllustrationHtml(
      'calibration',
      'No calibration buckets yet',
      'Run research with realized backtest outcomes to compare confidence levels against returns.',
    );
    return;
  }

  const values = bucketsEntries.map(([, v]) => Number(v || 0));
  const maxAbs = Math.max(0.02, ...values.map((v) => Math.abs(v))) * 1.2;

  const vw = 440;
  const vh = 205;
  const padL = 50;
  const padR = 16;
  const padT = 22;
  const padB = 42;
  const plotW = vw - padL - padR;
  const plotH = vh - padT - padB;
  const zeroY = padT + plotH / 2;

  // Check if all non-negative so baseline can sit lower cleanly
  const hasNegative = values.some((v) => v < 0);
  const baseZeroY = hasNegative ? zeroY : padT + plotH - 6;
  const availUp = baseZeroY - padT;

  const yFor = (val) => {
    if (hasNegative) {
      return baseZeroY - (val / maxAbs) * (plotH / 2);
    }
    return baseZeroY - (val / maxAbs) * availUp;
  };

  // Horizontal grid lines
  const gridVals = hasNegative ? [maxAbs, maxAbs / 2, 0, -maxAbs / 2, -maxAbs] : [maxAbs, maxAbs * 0.66, maxAbs * 0.33, 0];
  const gridLines = gridVals
    .map((gv) => {
      const y = yFor(gv);
      const isZero = Math.abs(gv) < 0.0001;
      return `
        <line x1="${padL}" y1="${y.toFixed(1)}" x2="${vw - padR}" y2="${y.toFixed(1)}" class="${isZero ? 'calib-zero-line' : 'calib-grid-line'}" />
        <text x="${padL - 7}" y="${(y + 3).toFixed(1)}" text-anchor="end" class="calib-axis-label">${formatPct(gv)}</text>
      `;
    })
    .join('');

  const slotW = plotW / bucketsEntries.length;
  const barW = Math.min(48, Math.max(22, slotW * 0.44));

  const bars = bucketsEntries
    .map(([label, rawVal], idx) => {
      const val = Number(rawVal || 0);
      const cx = padL + slotW * idx + slotW / 2;
      const yVal = yFor(val);
      const yTop = Math.min(baseZeroY, yVal);
      const h = Math.max(2, Math.abs(baseZeroY - yVal));
      const color = val < 0 ? '#b85d45' : '#557261';
      return `
        <g class="calib-bar-group" tabindex="0" role="img" aria-label="Bucket ${escapeHtml(label)}: average excess return ${escapeHtml(formatPct(val))}" data-bucket="${escapeHtml(label)}" data-ret="${escapeHtml(formatPct(val))}">
          <line class="calib-stem" x1="${cx.toFixed(1)}" y1="${baseZeroY.toFixed(1)}" x2="${cx.toFixed(1)}" y2="${yVal.toFixed(1)}" stroke="${color}" stroke-width="1.5" stroke-dasharray="2 2" opacity="0.5" />
          <rect class="calib-bar" x="${(cx - barW / 2).toFixed(1)}" y="${yTop.toFixed(1)}" width="${barW.toFixed(1)}" height="${h.toFixed(1)}" fill="${color}" fill-opacity="0.88" stroke="#172019" stroke-width="1.2" rx="1" />
          <circle cx="${cx.toFixed(1)}" cy="${yVal.toFixed(1)}" r="4.5" fill="${val < 0 ? '#f2cbc0' : '#e8c95e'}" stroke="#172019" stroke-width="1.4" />
          <text x="${cx.toFixed(1)}" y="${(val < 0 ? yVal + 15 : yTop - 9).toFixed(1)}" text-anchor="middle" font-family="ui-monospace,Consolas,monospace" font-size="9.5" font-weight="700" fill="${color}">${escapeHtml(formatPct(val))}</text>
          <text x="${cx.toFixed(1)}" y="${vh - 18}" text-anchor="middle" class="calib-axis-label" font-weight="700">${escapeHtml(label)}</text>
        </g>
      `;
    })
    .join('');

  // Plain-English calibration takeaway
  const isMonotonic = values.length >= 2 && values.every((v, i) => i === 0 || v >= values[i - 1]);
  const takeawayText = isMonotonic
    ? 'Takeaway: higher-confidence buckets earned stronger average excess returns in this sample — confidence appears well-ordered (keep validating out-of-sample).'
    : 'Takeaway: returns did not climb smoothly with confidence here — treat confidence scores cautiously until more signals settle.';

  containerEl.innerHTML = `
    <div class="calibration-chart-wrap">
      <div class="calib-tooltip" id="calib-tooltip" aria-live="polite"></div>
      <svg class="calibration-svg fx-optic-surface" viewBox="0 0 ${vw} ${vh}" role="img" aria-label="Confidence bucket vs average excess return calibration chart">
        <defs>
          <pattern id="calib-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <line x1="0" y1="0" x2="0" y2="6" stroke="rgba(23,32,25,0.06)" stroke-width="1" />
          </pattern>
        </defs>
        <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="url(#calib-hatch)" stroke="rgba(23,32,25,0.16)" stroke-width="1" />
        ${gridLines}
        ${bars}
        <text x="${padL + plotW / 2}" y="${vh - 3}" text-anchor="middle" class="calib-axis-label" letter-spacing="0.06em">CONFIDENCE BUCKET →</text>
      </svg>
      <div class="calib-takeaway ${isMonotonic ? '' : 'mixed'}">${escapeHtml(takeawayText)}</div>
    </div>
  `;

  // Wire interactive hover/focus tooltips
  const tooltip = containerEl.querySelector('#calib-tooltip');
  containerEl.querySelectorAll('.calib-bar-group').forEach((grp) => {
    const show = () => {
      if (!tooltip) return;
      tooltip.textContent = `${grp.dataset.bucket} → ${grp.dataset.ret} avg excess`;
      tooltip.classList.add('is-visible');
    };
    const hide = () => tooltip?.classList.remove('is-visible');
    grp.addEventListener('pointerenter', show);
    grp.addEventListener('pointerleave', hide);
    grp.addEventListener('focus', show);
    grp.addEventListener('blur', hide);
  });
}

/**
 * Outcomes Hit/Miss dot-plot bars showing return direction & magnitude at a glance.
 */
export function renderOutcomesDotPlot(containerEl, outcomes) {
  if (!containerEl) return;
  if (!outcomes.length) {
    containerEl.innerHTML = createEmptyIllustrationHtml(
      'outcomes',
      'No realized trades yet',
      'Once signals pass their horizon window, realized hit/miss results plot here automatically.',
    );
    return;
  }

  const maxAbs = Math.max(0.02, ...outcomes.map((o) => Math.abs(Number(o.excess_return ?? o.raw_return ?? 0)))) * 1.15;

  containerEl.innerHTML = outcomes
    .map((outcome) => {
      const ret = Number(outcome.excess_return ?? outcome.raw_return ?? 0);
      const frac = Math.min(48, (Math.abs(ret) / maxAbs) * 48);
      const isPos = ret >= 0;
      const barLeft = isPos ? 50 : 50 - frac;
      const dotLeft = isPos ? 50 + frac : 50 - frac;
      const dates =
        outcome.entry_date && outcome.exit_date
          ? `${escapeHtml(outcome.entry_date)} → ${escapeHtml(outcome.exit_date)}`
          : escapeHtml(outcome.ticker || '');

      return `
        <div class="outcome-dot-row">
          <div class="outcome-id-col">
            <strong>${escapeHtml(outcome.signal_id || 'Signal')}</strong>
            ${dates ? `<small>${dates}</small>` : ''}
          </div>
          <div class="outcome-plot-track" aria-label="Excess return ${escapeHtml(formatPct(ret))}">
            <span class="outcome-plot-zero"></span>
            <span class="outcome-plot-bar ${isPos ? 'positive' : 'negative'}" style="left:${barLeft.toFixed(1)}%;width:${frac.toFixed(1)}%"></span>
            <span class="outcome-plot-dot ${isPos ? 'positive' : 'negative'}" style="left:${dotLeft.toFixed(1)}%"></span>
          </div>
          <span class="outcome-ret-val ${isPos ? 'positive' : 'negative'}">${escapeHtml(formatPct(ret))}</span>
          <span class="outcome-stamp ${outcome.hit ? 'positive' : 'negative miss'}">${outcome.hit ? 'Hit' : 'Miss'}</span>
        </div>
      `;
    })
    .join('');
}

/**
 * Connected zine node-map flowchart for the Reasoning Trail (`plan → retrieve → reason → synthesise`).
 */
export function renderTrailNodeMap(containerEl, steps) {
  if (!containerEl) return;
  if (!steps.length) {
    containerEl.innerHTML = createEmptyIllustrationHtml('trail', 'No reasoning trail', 'Run research to trace how filings were planned, retrieved, and synthesized.');
    return;
  }

  const html = steps
    .map((step, i) => {
      const kind = String(step.kind || 'step').toLowerCase();
      const idxLabel = step.index ?? i + 1;
      const latency = step.tool_output?.latency_ms;
      const edges = step.tool_output?.n_graph_edges;
      const chunkIds = Array.isArray(step.evidence_chunk_ids) ? step.evidence_chunk_ids : [];
      const chips = [];
      if (latency != null) {
        chips.push(`<span class="trail-meta-pill">${escapeHtml(Number(latency).toFixed(1))} ms</span>`);
      }
      if (edges != null) {
        chips.push(`<span class="trail-meta-pill">${escapeHtml(edges)} graph edges</span>`);
      }
      if (chunkIds.length) {
        chips.push(`<span class="trail-meta-pill">${escapeHtml(chunkIds.length)} chunk${chunkIds.length === 1 ? '' : 's'}</span>`);
      }
      return `
        <div class="trail-node trail-node--${escapeHtml(kind)}">
          <div class="trail-rail-col">
            <span class="trail-badge-dot">${escapeHtml(idxLabel)}</span>
            <span class="trail-connector-line" aria-hidden="true"></span>
          </div>
          <div class="trail-card">
            <div class="trail-card-head">
              <span class="trail-kind-tag">${escapeHtml(step.kind || 'step')}</span>
            </div>
            <p>${escapeHtml(step.thought || '')}</p>
            ${chips.length ? `<div class="trail-chips">${chips.join('')}</div>` : ''}
          </div>
        </div>
      `;
    })
    .join('');

  containerEl.innerHTML = `<div class="trail-node-map">${html}</div>`;
}

const RESEARCH_STAGES = [
  { key: 'checking', label: 'Filings' },
  { key: 'planning', label: 'Plan' },
  { key: 'retrieving', label: 'Retrieve' },
  { key: 'reasoning', label: 'Reason' },
  { key: 'signals', label: 'Signals' },
  { key: 'writing', label: 'Memo' },
];

const INGEST_STAGES = [
  { key: 'queued', label: 'Queue' },
  { key: 'listing', label: 'EDGAR' },
  { key: 'downloading', label: 'Fetch' },
  { key: 'chunking', label: 'Chunk' },
  { key: 'embedding', label: 'Embed' },
  { key: 'graph', label: 'Graph' },
];

/**
 * Animated connected pipeline plotter bar inside #job-tracker and #ingest-toast.
 */
export function updatePipelinePlotter(el, kind = 'research', stageKey = '', state = 'running') {
  if (!el) return;
  const stages = kind === 'ingest' ? INGEST_STAGES : RESEARCH_STAGES;
  const mappedKey = stageKey === 'analysing' ? 'reasoning' : stageKey;
  let activeIdx = stages.findIndex((s) => s.key === mappedKey);
  if (state === 'done' || stageKey === 'done') activeIdx = stages.length;
  else if (activeIdx < 0) activeIdx = 0;

  const nodesHtml = stages
    .map((stage, idx) => {
      const isDone = idx < activeIdx;
      const isActive = idx === activeIdx && state !== 'done';
      const isErr = isActive && state === 'error';
      const nodeCls = isErr ? 'is-error' : isDone ? 'is-done' : isActive ? 'is-active' : '';
      const rail =
        idx < stages.length - 1
          ? `<span class="plotter-rail ${idx < activeIdx - 1 ? 'is-done' : idx === activeIdx - 1 && isActive ? 'is-active' : ''}" aria-hidden="true"></span>`
          : '';
      return `
        <div class="plotter-node ${nodeCls}">
          <span class="plotter-dot" aria-hidden="true"></span>
          <span class="plotter-lbl">${escapeHtml(stage.label)}</span>
        </div>
        ${rail}
      `;
    })
    .join('');

  el.innerHTML = `<div class="plotter-steps" aria-hidden="true">${nodesHtml}</div>`;
}

/**
 * Custom hand-drawn wireframe + torn-slip inline SVG empty/error illustrations.
 */
export function createEmptyIllustrationHtml(kind, title, copy) {
  const icons = {
    signals: `<svg viewBox="0 0 96 68" fill="none" stroke="currentColor" stroke-width="1.4" aria-hidden="true">
      <rect x="12" y="10" width="72" height="48" fill="#f6f7f4" stroke-dasharray="4 2" />
      <path d="M22 44 L36 34 L50 40 L66 22 L76 28" stroke="#557261" stroke-width="1.8" />
      <circle cx="66" cy="22" r="4" fill="#e8c95e" />
      <path d="M20 50 H76" stroke-dasharray="2 2" opacity="0.45" />
    </svg>`,
    calibration: `<svg viewBox="0 0 96 68" fill="none" stroke="currentColor" stroke-width="1.4" aria-hidden="true">
      <rect x="14" y="10" width="68" height="46" fill="#f6f7f4" stroke-dasharray="3 2" />
      <line x1="22" y1="46" x2="74" y2="46" />
      <rect x="28" y="34" width="10" height="12" fill="#d8e5d9" />
      <rect x="44" y="26" width="10" height="20" fill="#e8c95e" />
      <rect x="60" y="18" width="10" height="28" fill="#f2cbc0" />
    </svg>`,
    outcomes: `<svg viewBox="0 0 96 68" fill="none" stroke="currentColor" stroke-width="1.4" aria-hidden="true">
      <line x1="48" y1="12" x2="48" y2="56" stroke-dasharray="3 2" />
      <line x1="16" y1="22" x2="66" y2="22" stroke="#557261" stroke-width="2" />
      <circle cx="66" cy="22" r="4" fill="#557261" />
      <line x1="30" y1="36" x2="48" y2="36" stroke="#b85d45" stroke-width="2" />
      <circle cx="30" cy="36" r="4" fill="#b85d45" />
      <line x1="48" y1="50" x2="74" y2="50" stroke="#557261" stroke-width="2" />
      <circle cx="74" cy="50" r="4" fill="#e8c95e" />
    </svg>`,
    trail: `<svg viewBox="0 0 96 68" fill="none" stroke="currentColor" stroke-width="1.4" aria-hidden="true">
      <path d="M22 34 H74" stroke-dasharray="3 3" />
      <circle cx="22" cy="34" r="8" fill="#e8c95e" />
      <circle cx="48" cy="34" r="8" fill="#d8e5d9" />
      <circle cx="74" cy="34" r="8" fill="#f2cbc0" />
    </svg>`,
  };
  return `
    <div class="empty-zine-state">
      ${icons[kind] || icons.signals}
      <strong>${escapeHtml(title)}</strong>
      <p>${escapeHtml(copy)}</p>
    </div>
  `;
}

/**
 * Celebratory rubber-stamp entrance animation.
 */
export function stampElement(el) {
  if (!el || isReducedMotion()) return;
  el.classList.remove('stamp-entrance');
  void el.offsetWidth;
  el.classList.add('stamp-entrance');
}

function showInkCopyToast(message = 'Copied quote!') {
  const existing = document.querySelector('.ink-copy-toast');
  if (existing) existing.remove();
  const toast = document.createElement('div');
  toast.className = 'ink-copy-toast';
  toast.setAttribute('role', 'status');
  toast.textContent = message;
  document.body.appendChild(toast);
  window.setTimeout(() => toast.remove(), 1700);
}

/**
 * Wires copy-quote buttons and chunk-id cross-highlighting inside a rendered container.
 */
export function bindEvidenceInteractions(root = document) {
  root.querySelectorAll('.quote-copy-btn').forEach((btn) => {
    if (btn.dataset.bound === 'true') return;
    btn.dataset.bound = 'true';
    btn.addEventListener('click', async (event) => {
      event.preventDefault();
      event.stopPropagation();
      const quoteEl = btn.closest('.evidence-quote');
      const text = quoteEl?.dataset.rawQuote || quoteEl?.innerText || '';
      try {
        await navigator.clipboard.writeText(text);
      } catch {
        // Fallback copy for non-HTTPS local preview
        const area = document.createElement('textarea');
        area.value = text;
        area.style.position = 'fixed';
        area.style.opacity = '0';
        document.body.appendChild(area);
        area.select();
        document.execCommand?.('copy');
        area.remove();
      }
      btn.classList.add('copied');
      btn.textContent = '✓';
      showInkCopyToast('Quote copied!');
      window.setTimeout(() => {
        btn.classList.remove('copied');
        btn.textContent = '⧉';
      }, 1400);
    });
  });

  root.querySelectorAll('.chunk-pill[data-chunk-id]').forEach((pill) => {
    if (pill.dataset.bound === 'true') return;
    pill.dataset.bound = 'true';
    pill.addEventListener('click', () => {
      const id = pill.dataset.chunkId;
      document.querySelectorAll('.is-highlighted').forEach((el) => el.classList.remove('is-highlighted'));
      if (!id) return;
      const matches = document.querySelectorAll(`[data-chunk-id="${CSS.escape(id)}"]`);
      matches.forEach((m) => {
        const quote = m.closest('.evidence-quote');
        if (quote) quote.classList.add('is-highlighted');
        const finding = m.closest('.finding-item');
        if (finding) finding.classList.add('is-highlighted');
      });
      showInkCopyToast(`Linked: ${id}`);
    });
  });
}

/**
 * Renders the public CAPM & Walk-Forward Alpha Model Card from GET /model/card
 * (or offline snapshot fallback when disconnected).
 */
export function renderModelCard(containerEl, payload, { isOfflineFallback = false } = {}) {
  if (!containerEl) return;
  if (!payload || payload.status === 'not_available' || !payload.alpha_benchmark_oos) {
    containerEl.innerHTML = createEmptyIllustrationHtml(
      'calibration',
      'Model card not generated yet',
      'Run scripts/benchmark_capm_models.py to generate alpha_model_card.json and expose /model/card.',
    );
    return;
  }

  const sel = payload.selected_model || {};
  const ds = payload.dataset || {};
  const betaBench = payload.beta_forecast_benchmark || {};
  const alphaTable = payload.alpha_benchmark_oos || {};
  const meth = payload.methodology || {};
  const isSig = Boolean(sel.statistically_significant_at_95pct);
  const selMetrics = sel.oos_metrics || {};

  // Best beta forecast by R2
  const betaEntries = Object.entries(betaBench);
  const bestBeta = betaEntries.reduce(
    (best, cur) => (Number(cur[1]?.r2 ?? -999) > Number(best?.[1]?.r2 ?? -999) ? cur : best),
    betaEntries[0] || null,
  );
  const bestBetaLabel = bestBeta ? bestBeta[0].replace(/_/g, ' ') : '—';
  const bestBetaR2 = bestBeta ? Number(bestBeta[1]?.r2 ?? 0) : 0;

  const icMean = Number(selMetrics.cs_ic_mean ?? 0);
  const icT = Number(selMetrics.cs_ic_nw_tstat ?? 0);
  const sign = (v) => (v > 0 ? '+' : '');
  const shrink = Number(sel.empirical_bayes_shrinkage_factor ?? 1);
  const runtimeText = payload.runtime_loaded === false ? 'not loaded' : 'active (zero-PyTorch)';

  const sourceBadge = isOfflineFallback ? 'Offline snapshot' : 'Live /model/card';
  const statusClass = isSig ? 'mc-stamp--sig' : 'mc-stamp--damped';
  const statusLabel = isSig ? 'SIG @ 95% (|t| ≥ 1.96)' : `EB-damped ×${shrink.toFixed(2)}`;

  const betaRows = betaEntries
    .map(([name, st]) => {
      const r2 = Number(st?.r2 ?? 0);
      const barPct = Math.min(100, Math.max(2, Math.abs(r2) * 180));
      const isBest = bestBeta && bestBeta[0] === name;
      return `
        <tr class="${isBest ? 'is-selected' : ''}">
          <td>${escapeHtml(name.replace(/_/g, ' '))}${isBest ? '<span class="mc-sig-pill sel">BEST</span>' : ''}</td>
          <td>${escapeHtml(Number(st?.rmse ?? 0).toFixed(4))}</td>
          <td>${escapeHtml(Number(st?.mae ?? 0).toFixed(4))}</td>
          <td>
            <span class="mc-r2-cell">
              <span class="mc-r2-bar" aria-hidden="true"><span class="mc-r2-fill ${r2 < 0 ? 'neg' : ''}" style="width:${barPct.toFixed(1)}%"></span></span>
              <span class="${r2 >= 0 ? 'positive' : 'negative'}">${sign(r2)}${r2.toFixed(4)}</span>
            </span>
          </td>
          <td>${sign(Number(st?.corr ?? 0))}${Number(st?.corr ?? 0).toFixed(4)}</td>
        </tr>
      `;
    })
    .join('');

  const alphaEntries = Object.entries(alphaTable);
  const alphaRows = alphaEntries
    .map(([name, st]) => {
      const ic = Number(st?.cs_ic_mean ?? 0);
      const tstat = Number(st?.cs_ic_nw_tstat ?? 0);
      const pval = Number(st?.cs_ic_pvalue ?? 1);
      const sharpe = Number(st?.annualized_net_sharpe ?? 0);
      const annNet = Number(st?.annualized_net_return ?? 0) * 100;
      const hit = Number(st?.period_hit_rate ?? 0) * 100;
      const beta = Number(st?.ex_post_portfolio_beta ?? 0);
      const rowSig = ic > 0 && Math.abs(tstat) >= 1.96;
      const isSel = sel.family === name;
      const cls = [isSel ? 'is-selected' : '', rowSig ? 'is-sig' : ''].filter(Boolean).join(' ');
      const pill = rowSig
        ? '<span class="mc-sig-pill sig">SIG</span>'
        : isSel
          ? '<span class="mc-sig-pill sel">LIVE</span>'
          : '';
      return `
        <tr class="${cls}">
          <td>${escapeHtml(name.replace(/_/g, ' '))}${pill}</td>
          <td class="${ic > 0 ? 'positive' : ic < 0 ? 'negative' : ''}">${sign(ic)}${ic.toFixed(4)}</td>
          <td class="${rowSig ? 'positive' : Math.abs(tstat) >= 1.96 && ic < 0 ? 'negative' : ''}">${sign(tstat)}${tstat.toFixed(2)}</td>
          <td>${pval.toFixed(3)}</td>
          <td class="${sharpe > 0 ? 'positive' : sharpe < 0 ? 'negative' : ''}">${sign(sharpe)}${sharpe.toFixed(2)}</td>
          <td class="${annNet > 0 ? 'positive' : annNet < 0 ? 'negative' : ''}">${sign(annNet)}${annNet.toFixed(1)}%</td>
          <td>${sign(beta)}${beta.toFixed(2)}</td>
          <td>${hit.toFixed(1)}%</td>
        </tr>
      `;
    })
    .join('');

  const topWeights = (sel.top_feature_weights || []).slice(0, 8);
  const weightChips = topWeights.length
    ? topWeights
        .map((w) => {
          const val = Number(w.weight ?? 0);
          return `<span class="mc-weight-chip ${val >= 0 ? 'pos' : 'neg'}">${escapeHtml(w.feature)}: <strong>${sign(val)}${val.toFixed(5)}</strong></span>`;
        })
        .join('')
    : '';

  const singleAudit = Object.entries(payload.single_factor_audit || {});
  const auditHighlights = singleAudit
    .filter(([k]) => ['revenue_yoy', 'neg_sloan_accruals', 'gross_profitability', 'eps_sue_same_filing', 'sue_ni_yoy', 'mom_12_1_resid'].includes(k))
    .map(([name, st]) => {
      const ic = Number(st?.cs_ic_mean ?? 0);
      const t = Number(st?.cs_ic_nw_tstat ?? 0);
      const aT = Number(st?.ex_post_alpha_nw_tstat ?? 0);
      const isStrong = (ic > 0 && Math.abs(t) >= 1.96) || Math.abs(aT) >= 1.96;
      return `<span class="mc-weight-chip ${ic >= 0 ? 'pos' : 'neg'}">${escapeHtml(name)}: <strong>IC ${sign(ic)}${ic.toFixed(3)} (t=${sign(t)}${t.toFixed(2)}${isStrong ? '★' : ''})</strong></span>`;
    })
    .join('');

  const spanText =
    ds.start_date && ds.end_date ? `${escapeHtml(ds.start_date)} → ${escapeHtml(ds.end_date)}` : '—';
  const sampleText = `${Number(ds.total_samples || 0).toLocaleString()} obs · ${escapeHtml(ds.tickers_used ?? '—')} tickers`;
  const limitationHtml = meth.universe_limitation
    ? `<p class="mc-caveat"><strong>Disclosure:</strong> ${escapeHtml(meth.universe_limitation)}</p>`
    : '';
  const betaNoteHtml = payload.beta_panel_note
    ? `<p class="mc-caveat">${escapeHtml(payload.beta_panel_note)}</p>`
    : '';

  containerEl.innerHTML = `
    <div class="model-card-head">
      <div>
        <p class="eyebrow">Quantitative benchmark · /model/card</p>
        <h3>CAPM &amp; Walk-Forward Alpha Model Card</h3>
        <p class="model-card-sub">Strict point-in-time evaluation — Vasicek/Blume beta, purged folds, Newey-West HAC t-stats, net of round-trip costs.</p>
      </div>
      <div class="model-card-badges">
        <span class="mc-stamp ${statusClass}">${escapeHtml(statusLabel)}</span>
        <span class="mc-stamp mc-stamp--source">${escapeHtml(sourceBadge)}</span>
      </div>
    </div>

    <div class="model-card-summary">
      <div class="mc-stat">
        <span>Selected runtime model</span>
        <strong>${escapeHtml(sel.name || '—')}</strong>
        <small>${escapeHtml(sel.feature_mode || '—')} · ${escapeHtml(sel.n_features ?? '—')} features · ${escapeHtml(runtimeText)}</small>
      </div>
      <div class="mc-stat">
        <span>Best forward beta R²</span>
        <strong class="${bestBetaR2 >= 0 ? 'positive' : 'negative'}">${sign(bestBetaR2)}${bestBetaR2.toFixed(4)}</strong>
        <small>${escapeHtml(bestBetaLabel)} (vs const 1.0)</small>
      </div>
      <div class="mc-stat">
        <span>OOS CS IC (NW t-stat)</span>
        <strong class="${icMean > 0 && Math.abs(icT) >= 1.96 ? 'positive' : icMean < 0 ? 'negative' : ''}">${sign(icMean)}${icMean.toFixed(4)}</strong>
        <small>t = ${sign(icT)}${icT.toFixed(2)} · p = ${Number(selMetrics.cs_ic_pvalue ?? 1).toFixed(4)}</small>
      </div>
      <div class="mc-stat">
        <span>Benchmark span</span>
        <strong>${spanText}</strong>
        <small>${sampleText} · ${(payload.folds || []).length} folds</small>
      </div>
    </div>

    <div class="model-card-grid">
      <section class="paper-card mc-panel">
        <div class="section-heading">
          <div>
            <p class="eyebrow">Part A · Systematic risk</p>
            <h3>Forward beta forecast (t → t+21)</h3>
          </div>
        </div>
        <div class="mc-table-wrap">
          <table class="mc-table">
            <thead>
              <tr><th>Estimator</th><th>RMSE</th><th>MAE</th><th>R²</th><th>Corr</th></tr>
            </thead>
            <tbody>${betaRows}</tbody>
          </table>
        </div>
        ${betaNoteHtml}
      </section>

      <section class="paper-card mc-panel">
        <div class="section-heading">
          <div>
            <p class="eyebrow">Part B · Pure stock selection</p>
            <h3>OOS walk-forward alpha ladder</h3>
          </div>
        </div>
        <div class="mc-table-wrap">
          <table class="mc-table">
            <thead>
              <tr><th>Model</th><th>CS IC</th><th>NW t</th><th>p-val</th><th>Net Shp</th><th>Ann Net</th><th>β_p</th><th>Hit%</th></tr>
            </thead>
            <tbody>${alphaRows}</tbody>
          </table>
        </div>
      </section>
    </div>

    <div class="mc-notes">
      <p><strong>Target:</strong> ${escapeHtml(meth.target || 'CAPM Jensen alpha')}</p>
      <p><strong>Validation &amp; costs:</strong> ${escapeHtml(meth.validation || '')} ${meth.portfolio ? `· ${escapeHtml(meth.portfolio)}` : ''}</p>
      <p><strong>Runtime note:</strong> ${escapeHtml(meth.runtime_serving || 'Pure NumPy dot product (<2 ms)')}</p>
      ${auditHighlights ? `<div class="mc-weights-row"><span style="font-family:var(--mono);font-size:9px;font-weight:700;text-transform:uppercase;color:var(--muted);margin-right:4px">10y SEC factors:</span>${auditHighlights}</div>` : ''}
      ${weightChips ? `<div class="mc-weights-row"><span style="font-family:var(--mono);font-size:9px;font-weight:700;text-transform:uppercase;color:var(--muted);margin-right:4px">Top weights:</span>${weightChips}</div>` : ''}
      ${limitationHtml}
    </div>
  `;
}
