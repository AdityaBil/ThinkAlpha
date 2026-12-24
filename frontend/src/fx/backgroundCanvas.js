/**
 * ThinkAlpha — Full-viewport Living Desk Background Layer (`z-index: 0`, `pointer-events: none`)
 * - Procedural drafting millimeter grid + halftone dot matrix with parallax & fisheye warp
 * - Low-frequency analog Xerox toner grain tile (~6fps frame cadence)
 * - Soft flatbed scanner light sweep (CSS)
 * - Drifting archival vector ephemera in outer desk margins (outside dense text columns)
 */

import { getPrefs, isCoarsePointer, isReducedMotion, onFxChange } from './fxControls.js';
import { warpPoint } from './fisheyeLens.js';

function createEphemeraMarkup() {
  return `
    <div class="desk-fold-v"></div>
    <div class="desk-scanner-sweep"></div>
    <div class="desk-ephemera">
      <div class="ephemera-item ephemera-item--tl" data-parallax="0.06">
        <span class="ephemera-crop">⌜</span><br />
        <span>FIG. A // PIT</span>
      </div>
      <div class="ephemera-item ephemera-item--tr" data-parallax="-0.05">
        <span class="ephemera-crop">⌝</span><br />
        <span>T-0 · SEC</span>
      </div>
      <div class="ephemera-item ephemera-item--ml" data-parallax="0.09">
        <svg class="ephemera-candles" viewBox="0 0 48 38" fill="none" stroke="currentColor" stroke-width="1.2">
          <line x1="8" y1="6" x2="8" y2="30" /><rect x="5" y="13" width="6" height="10" fill="rgba(85,114,97,0.18)" />
          <line x1="20" y1="10" x2="20" y2="34" /><rect x="17" y="16" width="6" height="11" />
          <line x1="32" y1="4" x2="32" y2="26" /><rect x="29" y="8" width="6" height="12" fill="rgba(85,114,97,0.18)" />
          <path d="M4 32 L44 10" stroke-dasharray="3 3" opacity="0.6" />
        </svg>
        <div>01 / TAPE</div>
      </div>
      <div class="ephemera-item ephemera-item--mr" data-parallax="-0.07">
        <span class="ephemera-crop">+</span><br />
        <span>RRF · 0.55</span>
        <svg class="ephemera-candles ephemera-candles--alt" viewBox="0 0 48 38" fill="none" stroke="currentColor" stroke-width="1.1">
          <polygon points="24,4 42,14 42,28 24,36 6,28 6,14" stroke-dasharray="2 2" />
          <line x1="24" y1="4" x2="24" y2="36" opacity="0.5" />
          <line x1="6" y1="14" x2="42" y2="28" opacity="0.5" />
        </svg>
      </div>
      <div class="ephemera-item ephemera-item--bl" data-parallax="0.05">
        <span>ARCHIVE 02</span><br />
        <span class="ephemera-crop">⌞</span>
      </div>
      <div class="ephemera-item ephemera-item--br" data-parallax="-0.04">
        <span>10-K / 10-Q</span><br />
        <span class="ephemera-crop">⌟</span>
      </div>
    </div>
  `;
}

export function initBackgroundCanvas() {
  const host = document.getElementById('desk-fx-layer');
  if (!host || host.dataset.ready === 'true') return;
  host.dataset.ready = 'true';

  const gridCanvas = document.createElement('canvas');
  gridCanvas.className = 'desk-grid-canvas';

  const grainCanvas = document.createElement('canvas');
  grainCanvas.className = 'desk-grain-canvas';

  host.appendChild(gridCanvas);
  host.appendChild(grainCanvas);
  host.insertAdjacentHTML('beforeend', createEphemeraMarkup());

  const gCtx = gridCanvas.getContext('2d');
  const nCtx = grainCanvas.getContext('2d');
  const ephemeraEls = Array.from(host.querySelectorAll('[data-parallax]'));

  let vw = window.innerWidth;
  let vh = window.innerHeight;
  let dpr = Math.min(window.devicePixelRatio || 1, 2);

  // Small offscreen grain buffer tiled softly across viewport (super fast!)
  const grainTileSize = 180;
  const grainTile = document.createElement('canvas');
  grainTile.width = grainTileSize;
  grainTile.height = grainTileSize;
  const gtCtx = grainTile.getContext('2d');

  const regenerateGrain = () => {
    if (!gtCtx || !nCtx) return;
    const img = gtCtx.createImageData(grainTileSize, grainTileSize);
    const d = img.data;
    for (let i = 0; i < d.length; i += 4) {
      const v = Math.random() > 0.5 ? 24 : 210;
      d[i] = v;
      d[i + 1] = v;
      d[i + 2] = v - 6;
      d[i + 3] = Math.round(Math.random() * 190);
    }
    gtCtx.putImageData(img, 0, 0);
    const pattern = nCtx.createPattern(grainTile, 'repeat');
    if (pattern) {
      nCtx.clearRect(0, 0, grainCanvas.width, grainCanvas.height);
      nCtx.fillStyle = pattern;
      nCtx.fillRect(0, 0, grainCanvas.width, grainCanvas.height);
    }
  };

  const resize = () => {
    vw = window.innerWidth;
    vh = window.innerHeight;
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    gridCanvas.width = Math.round(vw * dpr);
    gridCanvas.height = Math.round(vh * dpr);
    gCtx?.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Grain canvas stays 1x resolution for crisp print softness & low CPU
    grainCanvas.width = Math.max(320, Math.round(vw * 0.65));
    grainCanvas.height = Math.max(240, Math.round(vh * 0.65));
    regenerateGrain();
    drawGrid(true);
  };

  let pointerX = vw * 0.5;
  let pointerY = vh * 0.4;
  let smoothPX = pointerX;
  let smoothPY = pointerY;
  let pointerInside = false;
  let scrollY = window.scrollY || 0;
  let lastGrainTime = 0;
  let dirty = true;
  let rafId = 0;

  const drawGrid = (forceStatic = false) => {
    if (!gCtx) return;
    const prefs = getPrefs();
    const useLens = prefs.lens && !isReducedMotion() && !isCoarsePointer() && pointerInside && !forceStatic;
    const lensRadius = 175;
    const lensStrength = 0.42;

    gCtx.clearRect(0, 0, vw, vh);

    // Soft cream drafting radial wash
    const bgGrad = gCtx.createRadialGradient(vw * 0.25, vh * 0.18, 40, vw * 0.5, vh * 0.5, Math.max(vw, vh) * 0.85);
    bgGrad.addColorStop(0, 'rgba(255, 255, 250, 0.55)');
    bgGrad.addColorStop(1, 'rgba(228, 226, 216, 0.28)');
    gCtx.fillStyle = bgGrad;
    gCtx.fillRect(0, 0, vw, vh);

    const gridStep = 40;
    const parX = ((smoothPX / Math.max(1, vw)) - 0.5) * -10;
    const parY = (scrollY * -0.14) % gridStep;
    const startX = (parX % gridStep) - gridStep;
    const startY = parY - gridStep;

    // Millimeter drafting grid lines (warped cleanly under cursor fisheye lens!)
    gCtx.lineWidth = 0.8;
    const segStep = useLens ? 22 : vh + 20;

    for (let x = startX, colIdx = 0; x <= vw + gridStep; x += gridStep, colIdx += 1) {
      const isMajor = colIdx % 4 === 0;
      gCtx.strokeStyle = isMajor ? 'rgba(85, 114, 97, 0.105)' : 'rgba(23, 32, 25, 0.045)';
      gCtx.beginPath();
      if (useLens && Math.abs(x - smoothPX) < lensRadius + 10) {
        for (let y = 0; y <= vh; y += segStep) {
          const p = warpPoint(x, y, smoothPX, smoothPY, lensRadius, lensStrength);
          if (y === 0) gCtx.moveTo(p.x, p.y);
          else gCtx.lineTo(p.x, p.y);
        }
      } else {
        gCtx.moveTo(x, 0);
        gCtx.lineTo(x, vh);
      }
      gCtx.stroke();
    }

    const hSegStep = useLens ? 22 : vw + 20;
    for (let y = startY, rowIdx = 0; y <= vh + gridStep; y += gridStep, rowIdx += 1) {
      const isMajor = rowIdx % 4 === 0;
      gCtx.strokeStyle = isMajor ? 'rgba(85, 114, 97, 0.105)' : 'rgba(23, 32, 25, 0.045)';
      gCtx.beginPath();
      if (useLens && Math.abs(y - smoothPY) < lensRadius + 10) {
        for (let x = 0; x <= vw; x += hSegStep) {
          const p = warpPoint(x, y, smoothPX, smoothPY, lensRadius, lensStrength);
          if (x === 0) gCtx.moveTo(p.x, p.y);
          else gCtx.lineTo(p.x, p.y);
        }
      } else {
        gCtx.moveTo(0, y);
        gCtx.lineTo(vw, y);
      }
      gCtx.stroke();
    }

    // Halftone drafting intersection dots (subtle bulge & sage tint inside lens)
    const dotParY = (scrollY * -0.22) % gridStep;
    const dotStartY = dotParY - gridStep;
    for (let y = dotStartY; y <= vh + gridStep; y += gridStep) {
      for (let x = startX; x <= vw + gridStep; x += gridStep) {
        if (useLens) {
          const p = warpPoint(x, y, smoothPX, smoothPY, lensRadius, lensStrength * 1.15);
          if (p.factor > 0.04) {
            gCtx.fillStyle = `rgba(85, 114, 97, ${(0.12 + p.factor * 0.24).toFixed(2)})`;
            gCtx.beginPath();
            gCtx.arc(p.x, p.y, 1.15 + p.factor * 1.75, 0, Math.PI * 2);
            gCtx.fill();
            continue;
          }
        }
        gCtx.fillStyle = 'rgba(23, 32, 25, 0.095)';
        gCtx.fillRect(x - 0.8, y - 0.8, 1.6, 1.6);
      }
    }

    // Update subtle scroll depth parallax for outer-margin archival ephemera
    ephemeraEls.forEach((el) => {
      const rate = Number(el.dataset.parallax || 0.05);
      el.style.transform = `translate3d(0, ${(scrollY * rate).toFixed(1)}px, 0)`;
    });
  };

  const loop = (now) => {
    rafId = 0;
    const prefs = getPrefs();
    const canAnimate = !isReducedMotion() && !prefs.calm && document.visibilityState !== 'hidden';

    // Lerp pointer for silky optical lens motion
    const dist = Math.hypot(pointerX - smoothPX, pointerY - smoothPY);
    if (dist > 0.4) {
      smoothPX += (pointerX - smoothPX) * 0.16;
      smoothPY += (pointerY - smoothPY) * 0.16;
      dirty = true;
    }

    if (dirty) {
      drawGrid(!canAnimate);
      dirty = false;
    }

    // Low-frequency analog Xerox toner grain (~6 fps cadence, never TV static!)
    if (canAnimate && prefs.grain && now - lastGrainTime > 170) {
      lastGrainTime = now;
      regenerateGrain();
    }

    if (canAnimate && (dist > 0.4 || prefs.grain)) {
      rafId = window.requestAnimationFrame(loop);
    }
  };

  const schedule = () => {
    if (!rafId) {
      rafId = window.requestAnimationFrame(loop);
    }
  };

  let resizeRaf = 0;
  const resizeObserver = new ResizeObserver(() => {
    if (resizeRaf) return;
    resizeRaf = window.requestAnimationFrame(() => {
      resizeRaf = 0;
      resize();
    });
  });
  resizeObserver.observe(document.documentElement);
  resize();

  window.addEventListener(
    'scroll',
    () => {
      scrollY = window.scrollY || 0;
      dirty = true;
      schedule();
    },
    { passive: true },
  );

  window.addEventListener(
    'pointermove',
    (e) => {
      if (isCoarsePointer() || isReducedMotion()) return;
      pointerX = e.clientX;
      pointerY = e.clientY;
      pointerInside = true;
      dirty = true;
      schedule();
    },
    { passive: true },
  );

  window.addEventListener('pointerleave', () => {
    pointerInside = false;
    dirty = true;
    schedule();
  });

  onFxChange(() => {
    dirty = true;
    schedule();
  });

  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible') {
      dirty = true;
      schedule();
    }
  });

  schedule();
}
