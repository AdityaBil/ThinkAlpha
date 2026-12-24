/**
 * ThinkAlpha — Wireframe Render System (Pure Canvas 2D 3D-Projection Math — zero Three.js!)
 * - Hero-to-workspace rotating wireframe market terrain / candlestick ribbon mesh
 * - Validation header faceted wireframe icosahedron/globe scaled to sample readiness
 * - Scroll-triggered SVG wireframe draw-in brackets (`IntersectionObserver`)
 * - Wireframe-to-solid "render pass" transitions on tab switch / run / ingest
 */

import { getPrefs, isCoarsePointer, isReducedMotion, onFxChange } from './fxControls.js';
import { warpPoint } from './fisheyeLens.js';

function project3D(x, y, z, width, height, fov = 320, dist = 4.2) {
  const scale = fov / (dist + z);
  return {
    x: width * 0.5 + x * scale,
    y: height * 0.5 + y * scale,
    z,
    scale,
  };
}

function rotateXY(x, y, z, rx, ry) {
  // Rotate around Y then X
  const cy = Math.cos(ry);
  const sy = Math.sin(ry);
  const x1 = x * cy + z * sy;
  const z1 = -x * sy + z * cy;
  const cx = Math.cos(rx);
  const sx = Math.sin(rx);
  const y2 = y * cx - z1 * sx;
  const z2 = y * sx + z1 * cx;
  return { x: x1, y: y2, z: z2 };
}

/**
 * 1) Wide panoramic wireframe horizon + animated candlestick tape stream
 *    (placed cleanly below <header class="topbar"> and above .landing-hero).
 */
function seededRand(n) {
  const x = Math.sin(n * 127.1 + 311.7) * 43758.5453123;
  return x - Math.floor(x);
}

function priceAtIndex(idx) {
  // Smooth multi-harmonic market drift with natural swings
  return (
    Math.sin(idx * 0.27) * 0.28 +
    Math.cos(idx * 0.11 + 1.3) * 0.24 +
    Math.sin(idx * 0.58 - 0.8) * 0.11 +
    (seededRand(idx) - 0.5) * 0.08
  );
}

function initTerrainCanvas(canvas) {
  if (!canvas) return null;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  let w = 1100;
  let h = 124;
  let dpr = Math.min(window.devicePixelRatio || 1, 2);
  let visible = true;
  let rafId = 0;
  let t = 0;
  let targetTiltX = 0.62;
  let targetTiltY = 0;
  let tiltX = targetTiltX;
  let tiltY = targetTiltY;
  let hoverX = null;
  let hoverY = null;

  const resize = () => {
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return;
    w = rect.width;
    h = rect.height;
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    render(t);
  };

  const render = (phase) => {
    ctx.clearRect(0, 0, w, h);

    // Subtle CRT phosphor vignette wash
    const glow = ctx.createRadialGradient(w * 0.52, h * 0.56, 20, w * 0.52, h * 0.56, w * 0.55);
    glow.addColorStop(0, 'rgba(127, 255, 228, 0.09)');
    glow.addColorStop(1, 'rgba(12, 18, 14, 0)');
    ctx.fillStyle = glow;
    ctx.fillRect(0, 0, w, h);

    const prefs = getPrefs();
    const useLens = prefs.lens && !isReducedMotion() && !isCoarsePointer() && hoverX != null;
    const lensR = 118;
    const lensS = 0.58;
    const mapPt = (x, y) => (useLens ? warpPoint(x, y, hoverX, hoverY, lensR, lensS) : { x, y, factor: 0 });

    // Faint horizontal reference gridlines
    ctx.lineWidth = 0.8;
    ctx.setLineDash([3, 5]);
    [0.24, 0.5, 0.76].forEach((frac, i) => {
      const gy = h * frac;
      ctx.strokeStyle = i === 1 ? 'rgba(242, 193, 78, 0.16)' : 'rgba(155, 232, 186, 0.1)';
      ctx.beginPath();
      const segs = useLens ? 28 : 2;
      for (let s = 0; s <= segs; s += 1) {
        const gx = (w * s) / segs;
        const p = mapPt(gx, gy);
        if (s === 0) ctx.moveTo(p.x, p.y);
        else ctx.lineTo(p.x, p.y);
      }
      ctx.stroke();
    });
    ctx.setLineDash([]);

    // 3D-projected deep wireframe horizon floor spanning full banner width
    const cols = Math.max(18, Math.min(34, Math.round(w / 38)));
    const rows = 5;
    const grid = [];
    for (let r = 0; r < rows; r += 1) {
      const rowPts = [];
      for (let c = 0; c < cols; c += 1) {
        const nx = (c / (cols - 1) - 0.5) * 9.8;
        const nz = (r / (rows - 1) - 0.5) * 2.1;
        const wave = Math.sin(nx * 0.72 + phase * 0.65) * 0.16 + Math.cos(nz * 1.9 - phase * 0.5) * 0.1;
        const rot = rotateXY(nx, -wave + 0.58, nz, tiltX, tiltY * 0.25);
        const p = project3D(rot.x, rot.y, rot.z, w, h + 18, Math.max(210, w * 0.25), 3.6);
        const wp = mapPt(p.x, p.y);
        rowPts.push({ x: wp.x, y: wp.y });
      }
      grid.push(rowPts);
    }

    for (let r = 0; r < rows; r += 1) {
      ctx.beginPath();
      for (let c = 0; c < cols; c += 1) {
        const p = grid[r][c];
        if (c === 0) ctx.moveTo(p.x, p.y);
        else ctx.lineTo(p.x, p.y);
      }
      ctx.strokeStyle = `rgba(127, 255, 228, ${(0.07 + (r / rows) * 0.18).toFixed(2)})`;
      ctx.lineWidth = 0.75;
      ctx.stroke();
    }
    for (let c = 0; c < cols; c += 1) {
      ctx.beginPath();
      for (let r = 0; r < rows; r += 1) {
        const p = grid[r][c];
        if (r === 0) ctx.moveTo(p.x, p.y);
        else ctx.lineTo(p.x, p.y);
      }
      ctx.strokeStyle = 'rgba(155, 232, 186, 0.09)';
      ctx.lineWidth = 0.65;
      ctx.stroke();
    }

    // Wide panoramic scrolling candlestick stream (OHLC bodies + wicks + MA line)
    const spacing = w < 520 ? 15 : 22;
    const padX = 18;
    const usableW = Math.max(120, w - padX * 2);
    const count = Math.ceil(usableW / spacing) + 2;
    const scrollIdx = phase * 0.55;
    const baseIdx = Math.floor(scrollIdx);
    const fracOffset = (scrollIdx - baseIdx) * spacing;
    const bodyW = Math.max(5, spacing * 0.44);
    const midY = h * 0.52;
    const ampY = h * 0.44;

    const maPoints = [];
    for (let i = 0; i < count; i += 1) {
      const candleIdx = baseIdx + i;
      const rawX = padX + i * spacing - fracOffset;
      if (rawX < -spacing || rawX > w + spacing) continue;

      const openVal = priceAtIndex(candleIdx - 1);
      const closeVal = priceAtIndex(candleIdx);
      // Slight live breathing wobble on the rightmost visible candle
      const isLead = i === count - 3;
      const liveDelta = isLead ? Math.sin(phase * 3.1) * 0.06 : 0;
      const cVal = closeVal + liveDelta;

      const wickUp = 0.06 + seededRand(candleIdx * 3 + 1) * 0.14;
      const wickDn = 0.06 + seededRand(candleIdx * 3 + 2) * 0.14;
      const hiVal = Math.max(openVal, cVal) + wickUp;
      const loVal = Math.min(openVal, cVal) - wickDn;

      const yOpen = midY - openVal * ampY;
      const yClose = midY - cVal * ampY;
      const yHigh = midY - hiVal * ampY;
      const yLow = midY - loVal * ampY;

      const pHigh = mapPt(rawX, yHigh);
      const pLow = mapPt(rawX, yLow);
      const pTop = mapPt(rawX, Math.min(yOpen, yClose));
      const pBot = mapPt(rawX, Math.max(yOpen, yClose));
      const pClose = mapPt(rawX, yClose);

      const bullish = cVal >= openVal;
      // Soft edge fade on far left & right margins
      const edgeFade = Math.min(1, (rawX - 6) / 68, (w - 6 - rawX) / 68);
      if (edgeFade <= 0.05) continue;

      const strokeCol = bullish
        ? `rgba(127, 255, 228, ${(0.88 * edgeFade).toFixed(2)})`
        : `rgba(239, 116, 86, ${(0.86 * edgeFade).toFixed(2)})`;
      const fillCol = bullish
        ? `rgba(127, 255, 228, ${(0.24 * edgeFade).toFixed(2)})`
        : `rgba(239, 116, 86, ${(0.52 * edgeFade).toFixed(2)})`;

      // Wick
      ctx.strokeStyle = strokeCol;
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      ctx.moveTo(pHigh.x, pHigh.y);
      ctx.lineTo(pLow.x, pLow.y);
      ctx.stroke();

      // Body (hollow glowing cyan for bullish, filled terracotta for bearish — crisp editorial look)
      const bh = Math.max(3.5, Math.abs(pBot.y - pTop.y));
      const bw = bodyW * (1 + pClose.factor * 0.25);
      ctx.fillStyle = fillCol;
      ctx.fillRect(pTop.x - bw / 2, pTop.y, bw, bh);
      ctx.strokeStyle = strokeCol;
      ctx.lineWidth = 1;
      ctx.strokeRect(pTop.x - bw / 2, pTop.y, bw, bh);

      // Moving-average coordinate (smoothed average of 4 nearby closes)
      const maVal =
        (priceAtIndex(candleIdx) +
          priceAtIndex(candleIdx - 1) +
          priceAtIndex(candleIdx - 2) +
          priceAtIndex(candleIdx - 3)) /
        4;
      const pMa = mapPt(rawX, midY - maVal * ampY);
      maPoints.push({ x: pMa.x, y: pMa.y, alpha: edgeFade });
    }

    // Amber dashed moving-average trend spline
    if (maPoints.length > 2) {
      ctx.save();
      ctx.strokeStyle = 'rgba(242, 193, 78, 0.72)';
      ctx.lineWidth = 1.3;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      maPoints.forEach((pt, idx) => {
        if (idx === 0) ctx.moveTo(pt.x, pt.y);
        else ctx.lineTo(pt.x, pt.y);
      });
      ctx.stroke();
      ctx.restore();

      // Glowing node on latest trend point
      const lastPt = maPoints[maPoints.length - 2] || maPoints[maPoints.length - 1];
      if (lastPt) {
        ctx.fillStyle = '#e8c95e';
        ctx.beginPath();
        ctx.arc(lastPt.x, lastPt.y, 2.8, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = 'rgba(232, 201, 94, 0.45)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.arc(lastPt.x, lastPt.y, 6 + Math.sin(phase * 3) * 1.6, 0, Math.PI * 2);
        ctx.stroke();
      }
    }
  };

  const step = () => {
    rafId = 0;
    const prefs = getPrefs();
    const canRun = visible && prefs.wireframe && !isReducedMotion() && !prefs.calm && document.visibilityState !== 'hidden';
    tiltX += (targetTiltX - tiltX) * 0.08;
    tiltY += (targetTiltY - tiltY) * 0.08;
    if (canRun) t += 0.018;
    render(t);
    if (canRun) {
      rafId = window.requestAnimationFrame(step);
    }
  };

  const kick = () => {
    if (!rafId && visible && getPrefs().wireframe) {
      rafId = window.requestAnimationFrame(step);
    }
  };

  const card = canvas.closest('.wireframe-stage-card') || canvas;
  card.addEventListener('pointermove', (e) => {
    const rect = canvas.getBoundingClientRect();
    hoverX = e.clientX - rect.left;
    hoverY = e.clientY - rect.top;
    const nx = hoverX / Math.max(1, w) - 0.5;
    const ny = hoverY / Math.max(1, h) - 0.5;
    targetTiltY = nx * 0.9;
    targetTiltX = 0.46 + ny * 0.45;
  });
  card.addEventListener('pointerleave', () => {
    hoverX = null;
    hoverY = null;
    targetTiltX = 0.62;
    targetTiltY = 0;
  });

  window.addEventListener(
    'scroll',
    () => {
      if (hoverX == null) {
        const s = Math.min(1, (window.scrollY || 0) / 900);
        targetTiltX = 0.42 + s * 0.34;
      }
    },
    { passive: true },
  );

  const io = new IntersectionObserver((entries) => {
    visible = entries[0]?.isIntersecting ?? true;
    if (visible) kick();
  });
  io.observe(canvas);

  const ro = new ResizeObserver(resize);
  ro.observe(canvas);
  resize();
  kick();

  onFxChange(() => kick());
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible') kick();
  });

  return { kick };
}

/**
 * 2) Validation faceted wireframe icosahedron/globe with orbital signal ring
 */
let globeReadiness = 0.1;

function buildIcosahedron() {
  const phi = (1 + Math.sqrt(5)) / 2;
  const raw = [
    [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
    [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
    [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
  ];
  const verts = raw.map(([x, y, z]) => {
    const l = Math.hypot(x, y, z);
    return { x: x / l, y: y / l, z: z / l };
  });
  const edges = [];
  for (let i = 0; i < verts.length; i += 1) {
    for (let j = i + 1; j < verts.length; j += 1) {
      const d = Math.hypot(verts[i].x - verts[j].x, verts[i].y - verts[j].y, verts[i].z - verts[j].z);
      if (d < 1.15) edges.push([i, j]);
    }
  }
  return { verts, edges };
}

function initValidationGlobe(canvas) {
  if (!canvas) return null;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  const { verts, edges } = buildIcosahedron();
  let w = 112;
  let h = 82;
  let dpr = Math.min(window.devicePixelRatio || 1, 2);
  let visible = false;
  let rafId = 0;
  let angleY = 0;
  let angleX = 0.35;
  let hover = false;

  const resize = () => {
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return;
    w = rect.width;
    h = rect.height;
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    render();
  };

  const render = () => {
    ctx.clearRect(0, 0, w, h);
    const radius = Math.min(w, h) * 0.34;
    const pts = verts.map((v) => {
      const rot = rotateXY(v.x * 1.1, v.y * 1.1, v.z * 1.1, angleX, angleY);
      return project3D(rot.x, rot.y, rot.z, w, h, radius * 2.7, 3.2);
    });

    // Orbital calibration ring
    ctx.save();
    ctx.translate(w / 2, h / 2);
    ctx.rotate(-0.28);
    ctx.strokeStyle = 'rgba(242, 193, 78, 0.35)';
    ctx.setLineDash([3, 3]);
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.ellipse(0, 0, radius * 1.25, radius * 0.36, 0, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();

    // Edges (dashed back edges, glowing cyan/gold front edges weighted by sample readiness)
    const solidThreshold = Math.round(edges.length * Math.max(0.18, Math.min(1, globeReadiness)));
    edges.forEach(([a, b], idx) => {
      const pa = pts[a];
      const pb = pts[b];
      const depth = (pa.z + pb.z) / 2;
      const alpha = Math.max(0.14, Math.min(0.9, 0.65 - depth * 0.42));
      const isSolid = idx < solidThreshold;
      ctx.beginPath();
      ctx.setLineDash(isSolid ? [] : [2, 2]);
      ctx.moveTo(pa.x, pa.y);
      ctx.lineTo(pb.x, pb.y);
      ctx.strokeStyle =
        globeReadiness >= 1
          ? `rgba(127, 255, 228, ${alpha.toFixed(2)})`
          : isSolid
            ? `rgba(242, 193, 78, ${alpha.toFixed(2)})`
            : `rgba(155, 232, 186, ${(alpha * 0.55).toFixed(2)})`;
      ctx.lineWidth = isSolid ? 1.15 : 0.7;
      ctx.stroke();
    });
    ctx.setLineDash([]);

    // Vertex nodes
    pts.forEach((p) => {
      if (p.z < 0.25) {
        ctx.fillStyle = globeReadiness >= 1 ? '#7fffe4' : '#e8c95e';
        ctx.beginPath();
        ctx.arc(p.x, p.y, 1.5, 0, Math.PI * 2);
        ctx.fill();
      }
    });
  };

  const step = () => {
    rafId = 0;
    const prefs = getPrefs();
    const canRun = visible && prefs.wireframe && !isReducedMotion() && !prefs.calm && document.visibilityState !== 'hidden';
    if (canRun) {
      angleY += hover ? 0.032 : 0.012;
      angleX = 0.35 + Math.sin(angleY * 0.6) * 0.14;
    }
    render();
    if (canRun) rafId = window.requestAnimationFrame(step);
  };

  const kick = () => {
    if (!rafId && visible && getPrefs().wireframe) {
      rafId = window.requestAnimationFrame(step);
    }
  };

  const holder = canvas.parentElement || canvas;
  holder.addEventListener('pointerenter', () => { hover = true; });
  holder.addEventListener('pointerleave', () => { hover = false; });

  const io = new IntersectionObserver((entries) => {
    visible = entries[0]?.isIntersecting ?? false;
    if (visible) {
      resize();
      kick();
    }
  });
  io.observe(holder);

  const ro = new ResizeObserver(resize);
  ro.observe(holder);
  resize();

  onFxChange(() => kick());
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible') kick();
  });

  return { kick, render };
}

let globeHandle = null;

export function updateValidationWireframe(nSignals = 0, target = 30) {
  globeReadiness = Math.max(0.08, Math.min(1, nSignals / Math.max(1, target)));
  const tag = document.getElementById('validation-wireframe-tag');
  if (tag) {
    tag.textContent = `${nSignals}/${target} READY`;
  }
  globeHandle?.render?.();
}

/**
 * 3) Scroll-triggered wireframe draw-in corner registration brackets
 */
function attachWireframeDrawBrackets() {
  const targets = document.querySelectorAll('[data-wire-draw]');
  if (!targets.length) return;

  targets.forEach((el) => {
    if (el.querySelector('.wire-draw-svg')) return;
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('class', 'wire-draw-svg');
    svg.setAttribute('viewBox', '0 0 100 100');
    svg.setAttribute('preserveAspectRatio', 'none');
    svg.setAttribute('aria-hidden', 'true');
    svg.innerHTML = `
      <rect class="wire-draw-path" x="0.5" y="0.5" width="99" height="99" pathLength="1200" />
      <path class="wire-draw-brackets" d="M 0 12 L 0 0 L 12 0 M 88 0 L 100 0 L 100 12 M 100 88 L 100 100 L 88 100 M 12 100 L 0 100 L 0 88" pathLength="80" vector-effect="non-scaling-stroke" />
    `;
    el.appendChild(svg);
  });

  if (isReducedMotion()) {
    targets.forEach((el) => el.classList.add('is-wired-in'));
    return;
  }

  const io = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add('is-wired-in');
          io.unobserve(entry.target);
        }
      });
    },
    { threshold: 0.14 },
  );
  targets.forEach((el) => io.observe(el));
}

/**
 * 4) Wireframe-to-solid "render pass" transition sweep (~480ms)
 */
export function triggerRenderPass(containerEl, label = 'RENDERING VIEW') {
  if (!containerEl || isReducedMotion() || !getPrefs().wireframe || getPrefs().calm) return;

  // Ensure positioning context without altering layout
  const computed = window.getComputedStyle(containerEl).position;
  if (computed === 'static') {
    containerEl.style.position = 'relative';
  }

  const prev = containerEl.querySelector(':scope > .render-pass-overlay');
  if (prev) prev.remove();

  const overlay = document.createElement('div');
  overlay.className = 'render-pass-overlay';
  overlay.setAttribute('aria-hidden', 'true');
  overlay.innerHTML = `
    <div class="render-pass-scanline"></div>
    <span class="render-pass-label">${label}</span>
  `;
  containerEl.appendChild(overlay);
  window.setTimeout(() => overlay.remove(), 500);
}

export function initWireframeSystem() {
  initTerrainCanvas(document.getElementById('hero-wireframe-canvas'));
  globeHandle = initValidationGlobe(document.getElementById('validation-wireframe-canvas'));
  attachWireframeDrawBrackets();
}
