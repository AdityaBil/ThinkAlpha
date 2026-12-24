/**
 * ThinkAlpha — User-controlled Zine FX state & floating bottom-right control pill.
 * Persists preferences in localStorage and strictly honors prefers-reduced-motion.
 */

const STORAGE_KEY = 'thinkalpha_fx_prefs';

const DEFAULT_PREFS = {
  lens: true,
  wireframe: true,
  grain: true,
  calm: false,
  loupe: false,
};

let prefs = { ...DEFAULT_PREFS };
let reducedMotionQuery = null;
let coarsePointerQuery = null;
const listeners = new Set();

function loadPrefs() {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return { ...DEFAULT_PREFS };
    const parsed = JSON.parse(raw);
    return {
      lens: parsed.lens !== false,
      wireframe: parsed.wireframe !== false,
      grain: parsed.grain !== false,
      calm: parsed.calm === true,
      loupe: parsed.loupe === true,
    };
  } catch {
    return { ...DEFAULT_PREFS };
  }
}

function savePrefs() {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(prefs));
  } catch {
    // ignore private browsing quota errors
  }
}

function applyAttributes() {
  const root = document.documentElement;
  const reduced = isReducedMotion();
  root.dataset.fxLens = prefs.lens && !reduced ? 'on' : 'off';
  root.dataset.fxWireframe = prefs.wireframe ? 'on' : 'off';
  root.dataset.fxGrain = prefs.grain ? 'on' : 'off';
  root.dataset.fxCalm = prefs.calm || reduced ? 'on' : 'off';
  root.dataset.fxLoupe = prefs.loupe && prefs.lens && !reduced ? 'on' : 'off';
}

function notify() {
  applyAttributes();
  const snapshot = getPrefs();
  listeners.forEach((cb) => {
    try {
      cb(snapshot);
    } catch {
      // keep sibling listeners running
    }
  });
}

export function isReducedMotion() {
  return Boolean(reducedMotionQuery?.matches);
}

export function isCoarsePointer() {
  return Boolean(coarsePointerQuery?.matches);
}

export function shouldAnimate() {
  return !isReducedMotion() && !prefs.calm && document.visibilityState !== 'hidden';
}

export function getPrefs() {
  return {
    ...prefs,
    reducedMotion: isReducedMotion(),
    coarsePointer: isCoarsePointer(),
  };
}

export function setPref(key, value) {
  if (!(key in DEFAULT_PREFS)) return;
  prefs = { ...prefs, [key]: Boolean(value) };
  // Turning Lens off also disables the visible loupe reticle
  if (key === 'lens' && !prefs.lens) {
    prefs.loupe = false;
  }
  savePrefs();
  notify();
  syncDrawerUI();
}

export function onFxChange(cb) {
  listeners.add(cb);
  return () => listeners.delete(cb);
}

let drawerEl = null;

function syncDrawerUI() {
  if (!drawerEl) return;
  drawerEl.querySelectorAll('.fx-chip[data-fx-key]').forEach((btn) => {
    const key = btn.dataset.fxKey;
    const isOn = Boolean(prefs[key]);
    btn.setAttribute('aria-pressed', String(isOn));
    const stateSpan = btn.querySelector('.fx-chip-state');
    if (stateSpan) stateSpan.textContent = isOn ? 'on' : 'off';
    if (key === 'loupe') {
      btn.disabled = !prefs.lens || isReducedMotion() || isCoarsePointer();
    }
  });
}

function renderControlPill() {
  if (document.getElementById('fx-controls')) return;

  const wrap = document.createElement('div');
  wrap.id = 'fx-controls';
  wrap.className = 'fx-controls';
  wrap.setAttribute('aria-label', 'Visual effects controls');

  const drawer = document.createElement('div');
  drawer.className = 'fx-controls-drawer';
  drawer.id = 'fx-controls-drawer';
  drawer.hidden = true;
  drawer.innerHTML = `
    <div class="fx-drawer-title">
      <span>Zine Lab FX</span>
      <span>saved</span>
    </div>
    <button type="button" class="fx-chip" data-fx-key="lens" aria-pressed="true">
      <span class="fx-chip-left">◎ Lens</span>
      <span class="fx-chip-state">on</span>
    </button>
    <button type="button" class="fx-chip" data-fx-key="loupe" aria-pressed="false">
      <span class="fx-chip-left">⌕ Loupe mode</span>
      <span class="fx-chip-state">off</span>
    </button>
    <button type="button" class="fx-chip" data-fx-key="wireframe" aria-pressed="true">
      <span class="fx-chip-left">◇ Wireframe</span>
      <span class="fx-chip-state">on</span>
    </button>
    <button type="button" class="fx-chip" data-fx-key="grain" aria-pressed="true">
      <span class="fx-chip-left">▤ Grain</span>
      <span class="fx-chip-state">on</span>
    </button>
    <button type="button" class="fx-chip" data-fx-key="calm" aria-pressed="false">
      <span class="fx-chip-left">≈ Calm</span>
      <span class="fx-chip-state">off</span>
    </button>
  `;

  const toggle = document.createElement('button');
  toggle.type = 'button';
  toggle.className = 'fx-controls-toggle';
  toggle.id = 'fx-controls-toggle';
  toggle.setAttribute('aria-expanded', 'false');
  toggle.setAttribute('aria-controls', 'fx-controls-drawer');
  toggle.innerHTML = '<span>✦</span><span>FX</span>';

  toggle.addEventListener('click', () => {
    const opening = drawer.hidden;
    drawer.hidden = !opening;
    toggle.setAttribute('aria-expanded', String(opening));
    if (opening) syncDrawerUI();
  });

  drawer.querySelectorAll('.fx-chip[data-fx-key]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const key = btn.dataset.fxKey;
      setPref(key, !prefs[key]);
    });
  });

  // Close drawer on Escape
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && !drawer.hidden) {
      drawer.hidden = true;
      toggle.setAttribute('aria-expanded', 'false');
      toggle.focus();
    }
  });

  wrap.appendChild(drawer);
  wrap.appendChild(toggle);
  document.body.appendChild(wrap);
  drawerEl = drawer;
  syncDrawerUI();
}

export function initFxControls() {
  reducedMotionQuery = window.matchMedia?.('(prefers-reduced-motion: reduce)') || null;
  coarsePointerQuery = window.matchMedia?.('(pointer: coarse)') || null;
  prefs = loadPrefs();
  applyAttributes();
  renderControlPill();

  const handleMediaChange = () => {
    notify();
    syncDrawerUI();
  };
  reducedMotionQuery?.addEventListener?.('change', handleMediaChange);
  coarsePointerQuery?.addEventListener?.('change', handleMediaChange);
  document.addEventListener('visibilitychange', notify);

  return getPrefs();
}
