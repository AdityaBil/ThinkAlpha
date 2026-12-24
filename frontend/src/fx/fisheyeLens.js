/**
 * ThinkAlpha — Interactive Fisheye / Barrel Lens Distortion Engine.
 * - Shared radial coordinate warp helper for Canvas 2D grids & 3D wireframes
 * - Cached radial normal-map data URL feeding inline SVG <feDisplacementMap>
 *   (strictly for decorative graphic surfaces, NEVER text prose/inputs/header/.poster-stage)
 * - Optional interactive "Loupe Mode" glass reticle with live zoomed halftone/grid optic canvas
 * - Micro-fisheye elastic pulse feedback on decorative badges/stamps/KPI frames
 */

import { getPrefs, isCoarsePointer, isReducedMotion, onFxChange } from './fxControls.js';

/**
 * Radial barrel/fisheye displacement for a single 2D point.
 * Returns { x, y, factor } where factor is 0..1 proximity inside lens radius.
 */
export function warpPoint(x, y, cx, cy, radius = 155, strength = 0.42) {
  if (cx == null || cy == null || radius <= 0 || strength === 0) {
    return { x, y, factor: 0 };
  }
  const dx = x - cx;
  const dy = y - cy;
  const distSq = dx * dx + dy * dy;
  if (distSq >= radius * radius || distSq < 0.0001) {
    return { x, y, factor: 0 };
  }
  const dist = Math.sqrt(distSq);
  const t = dist / radius; // 0 center -> 1 rim
  // Smooth bell-shaped outward magnification bulge that vanishes cleanly at t=1
  const bulge = Math.sin(t * Math.PI) * strength;
  const factor = Math.pow(1 - t, 1.4);
  const scale = 1 + bulge * 0.55;
  return {
    x: cx + dx * scale,
    y: cy + dy * scale,
    factor,
  };
}

/**
 * Generates a smooth radial displacement normal-map PNG for SVG <feDisplacementMap>.
 * R encodes X offset (128 neutral), G encodes Y offset (128 neutral).
 */
function buildRadialDisplacementMap(size = 160) {
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (!ctx) return '';

  const img = ctx.createImageData(size, size);
  const data = img.data;
  const half = size / 2;

  for (let y = 0; y < size; y += 1) {
    for (let x = 0; x < size; x += 1) {
      const nx = (x - half) / half;
      const ny = (y - half) / half;
      const r = Math.sqrt(nx * nx + ny * ny);
      let rx = 0;
      let gy = 0;
      if (r > 0.0001 && r < 1) {
        // Outward barrel push stronger near mid-ring, zero at edges
        const push = Math.pow(1 - r, 1.25) * r * 1.45;
        rx = -(nx / r) * push;
        gy = -(ny / r) * push;
      }
      const idx = (y * size + x) * 4;
      data[idx] = Math.max(0, Math.min(255, Math.round(128 + rx * 127)));
      data[idx + 1] = Math.max(0, Math.min(255, Math.round(128 + gy * 127)));
      data[idx + 2] = 128;
      data[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return canvas.toDataURL('image/png');
}

function injectFisheyeFilterDef() {
  const defs = document.querySelector('.fx-svg-defs defs');
  if (!defs || document.getElementById('fx-fisheye-filter')) return;

  const mapUrl = buildRadialDisplacementMap(160);
  if (!mapUrl) return;

  const ns = 'http://www.w3.org/2000/svg';
  const filter = document.createElementNS(ns, 'filter');
  filter.setAttribute('id', 'fx-fisheye-filter');
  filter.setAttribute('x', '-10%');
  filter.setAttribute('y', '-10%');
  filter.setAttribute('width', '120%');
  filter.setAttribute('height', '120%');
  filter.setAttribute('color-interpolation-filters', 'sRGB');

  const feImg = document.createElementNS(ns, 'feImage');
  feImg.setAttribute('href', mapUrl);
  feImg.setAttribute('result', 'dispMap');
  feImg.setAttribute('preserveAspectRatio', 'none');

  const feDisp = document.createElementNS(ns, 'feDisplacementMap');
  feDisp.setAttribute('in', 'SourceGraphic');
  feDisp.setAttribute('in2', 'dispMap');
  feDisp.setAttribute('scale', '18');
  feDisp.setAttribute('xChannelSelector', 'R');
  feDisp.setAttribute('yChannelSelector', 'G');

  filter.appendChild(feImg);
  filter.appendChild(feDisp);
  defs.appendChild(filter);
}

let loupeEl = null;
let loupeCanvas = null;
let loupeCtx = null;
let pointerX = -999;
let pointerY = -999;
let smoothX = -999;
let smoothY = -999;
let loupeRaf = 0;

function isInsideExclusionZone(target) {
  if (!target || typeof target.closest !== 'function') return false;
  return Boolean(
    target.closest(
      '.topbar, .poster-stage, input, textarea, select, .report-copy, .evidence-quote, .fx-controls',
    ),
  );
}

function createLoupeReticle() {
  if (document.getElementById('fx-loupe-reticle')) return;
  const el = document.createElement('div');
  el.id = 'fx-loupe-reticle';
  el.className = 'fx-loupe-reticle';
  el.setAttribute('aria-hidden', 'true');

  const canvas = document.createElement('canvas');
  const size = 176;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = size * dpr;
  canvas.height = size * dpr;
  const ctx = canvas.getContext('2d');
  ctx?.scale(dpr, dpr);

  const cross = document.createElement('div');
  cross.className = 'fx-loupe-crosshair';
  const label = document.createElement('span');
  label.className = 'fx-loupe-label';
  label.textContent = '2.0× OPTIC';

  el.appendChild(canvas);
  el.appendChild(cross);
  el.appendChild(label);
  document.body.appendChild(el);

  loupeEl = el;
  loupeCanvas = canvas;
  loupeCtx = ctx;
}

function drawLoupeOptic() {
  if (!loupeCtx || !loupeEl) return;
  const size = 176;
  const half = size / 2;
  const r = half - 4;
  loupeCtx.clearRect(0, 0, size, size);

  loupeCtx.save();
  loupeCtx.beginPath();
  loupeCtx.arc(half, half, r, 0, Math.PI * 2);
  loupeCtx.clip();

  // Render magnified barrel-warped drafting grid matching global coordinates
  const scrollY = window.scrollY || 0;
  const step = 18; // zoomed visual grid spacing
  const offsetX = -((smoothX * 1.45) % step);
  const offsetY = -(((smoothY + scrollY) * 1.45) % step);

  loupeCtx.strokeStyle = 'rgba(85, 114, 97, 0.28)';
  loupeCtx.lineWidth = 0.85;
  for (let gx = offsetX - step; gx <= size + step; gx += step) {
    loupeCtx.beginPath();
    for (let gy = 0; gy <= size; gy += 8) {
      const p = warpPoint(gx, gy, half, half, r, 0.72);
      if (gy === 0) loupeCtx.moveTo(p.x, p.y);
      else loupeCtx.lineTo(p.x, p.y);
    }
    loupeCtx.stroke();
  }
  for (let gy = offsetY - step; gy <= size + step; gy += step) {
    loupeCtx.beginPath();
    for (let gx = 0; gx <= size; gx += 8) {
      const p = warpPoint(gx, gy, half, half, r, 0.72);
      if (gx === 0) loupeCtx.moveTo(p.x, p.y);
      else loupeCtx.lineTo(p.x, p.y);
    }
    loupeCtx.stroke();
  }

  // Magnified halftone dots bending under barrel lens
  const dotStep = 14;
  const dox = -((smoothX * 1.35) % dotStep);
  const doy = -(((smoothY + scrollY) * 1.35) % dotStep);
  loupeCtx.fillStyle = 'rgba(23, 32, 25, 0.16)';
  for (let dy = doy; dy <= size; dy += dotStep) {
    for (let dx = dox; dx <= size; dx += dotStep) {
      const p = warpPoint(dx, dy, half, half, r, 0.8);
      const radius = 0.8 + p.factor * 1.4;
      loupeCtx.beginPath();
      loupeCtx.arc(p.x, p.y, radius, 0, Math.PI * 2);
      loupeCtx.fill();
    }
  }

  // Subtle curved glass specular reflection
  const grad = loupeCtx.createRadialGradient(half * 0.65, half * 0.55, 6, half, half, r);
  grad.addColorStop(0, 'rgba(255, 255, 255, 0.34)');
  grad.addColorStop(0.45, 'rgba(127, 255, 228, 0.05)');
  grad.addColorStop(1, 'rgba(23, 32, 25, 0.14)');
  loupeCtx.fillStyle = grad;
  loupeCtx.fillRect(0, 0, size, size);

  loupeCtx.restore();
}

function tickLoupe() {
  loupeRaf = 0;
  const prefs = getPrefs();
  if (!prefs.loupe || !prefs.lens || isReducedMotion() || isCoarsePointer() || pointerX < -500) {
    loupeEl?.classList.remove('is-active');
    return;
  }
  smoothX += (pointerX - smoothX) * 0.24;
  smoothY += (pointerY - smoothY) * 0.24;
  if (loupeEl) {
    loupeEl.style.left = `${smoothX}px`;
    loupeEl.style.top = `${smoothY}px`;
  }
  drawLoupeOptic();
  if (Math.hypot(pointerX - smoothX, pointerY - smoothY) > 0.35) {
    loupeRaf = window.requestAnimationFrame(tickLoupe);
  }
}

export function triggerOpticPulse(el) {
  if (!el || isReducedMotion() || !getPrefs().lens) return;
  el.classList.remove('is-optic-pulse');
  // Force reflow once to restart keyframe
  void el.offsetWidth;
  el.classList.add('is-optic-pulse');
}

export function initFisheyeLens() {
  injectFisheyeFilterDef();
  createLoupeReticle();

  const onMove = (event) => {
    if (isCoarsePointer() || isReducedMotion()) return;
    const prefs = getPrefs();
    if (!prefs.loupe || !prefs.lens) {
      loupeEl?.classList.remove('is-active');
      return;
    }
    if (isInsideExclusionZone(event.target)) {
      loupeEl?.classList.remove('is-active');
      return;
    }
    pointerX = event.clientX;
    pointerY = event.clientY;
    if (smoothX < -500) {
      smoothX = pointerX;
      smoothY = pointerY;
    }
    loupeEl?.classList.add('is-active');
    if (!loupeRaf) {
      loupeRaf = window.requestAnimationFrame(tickLoupe);
    }
  };

  const onLeave = () => {
    loupeEl?.classList.remove('is-active');
  };

  window.addEventListener('pointermove', onMove, { passive: true });
  window.addEventListener('pointerleave', onLeave, { passive: true });

  // Elastic micro-fisheye spring pulses on decorative stamps/badges on hover
  document.addEventListener('pointerenter', (event) => {
    if (isCoarsePointer() || isReducedMotion() || !getPrefs().lens) return;
    const target = event.target;
    if (
      target instanceof Element &&
      !target.closest('.topbar, .poster-stage') &&
      target.matches('.mode-badge, .archival-tag, .step-number, .finding-category, .direction-badge')
    ) {
      triggerOpticPulse(target);
    }
  }, true);

  onFxChange((next) => {
    if (!next.loupe || !next.lens || next.reducedMotion || next.coarsePointer) {
      loupeEl?.classList.remove('is-active');
    }
  });
}
