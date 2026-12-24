/**
 * ThinkAlpha — Liquid Cursor Reveal → CRT Distortion Title ("Think Smarter / Trade better")
 *
 * Uses an inline SVG <mask> with gooey metaball threshold (<feGaussianBlur> + <feColorMatrix>)
 * + organic liquid edge wobble (<feTurbulence> + <feDisplacementMap>) driving a pixel-aligned
 * CRT phosphor duplicate layer (`aria-hidden="true"`).
 *
 * HARD LOCKS:
 * - Strictly wraps ONLY the "Think Smarter" and "Trade better" lines inside `.landing-hero h1`.
 * - `.tagline-punchline` stays outside, verbatim, crisp, static, and 100% legible.
 */

import { isCoarsePointer, isReducedMotion, onFxChange } from './fxControls.js';

const SVG_NS = 'http://www.w3.org/2000/svg';
const BLOB_COUNT = 13;

function createSvgEl(tag, attrs = {}) {
  const el = document.createElementNS(SVG_NS, tag);
  Object.entries(attrs).forEach(([k, v]) => el.setAttribute(k, String(v)));
  return el;
}

export function initLiquidTitleReveal() {
  const h1 = document.querySelector('.landing-hero h1');
  if (!h1 || h1.querySelector('.title-reveal-stage')) return;

  const tagline = h1.querySelector('.tagline-punchline');
  if (!tagline) return;

  // Gather ONLY the DOM nodes before `.tagline-punchline` (the "Think Smarter / Trade better" lines)
  const nodesToWrap = [];
  for (const node of Array.from(h1.childNodes)) {
    if (node === tagline) break;
    nodesToWrap.push(node);
  }
  // Remove trailing <br> right before tagline so spacing stays identical
  while (
    nodesToWrap.length &&
    nodesToWrap[nodesToWrap.length - 1].nodeType === 1 &&
    nodesToWrap[nodesToWrap.length - 1].tagName === 'BR'
  ) {
    nodesToWrap.pop();
  }

  const stage = document.createElement('span');
  stage.className = 'title-reveal-stage';

  const baseLayer = document.createElement('span');
  baseLayer.className = 'title-base-layer';
  nodesToWrap.forEach((node) => baseLayer.appendChild(node));

  const baseHtmlClone = baseLayer.innerHTML;

  // Decorative CRT reveal layer (aria-hidden so screen readers read heading once!)
  const crtLayer = document.createElement('span');
  crtLayer.className = 'title-crt-layer';
  crtLayer.setAttribute('aria-hidden', 'true');
  crtLayer.innerHTML = `
    <span class="crt-text-stack">
      <span class="crt-channel crt-channel--cyan">${baseHtmlClone}</span>
      <span class="crt-channel crt-channel--terra">${baseHtmlClone}</span>
      <span class="crt-channel crt-channel--sage">${baseHtmlClone}</span>
      <span class="crt-channel crt-channel--slice">${baseHtmlClone}</span>
      <span class="crt-channel crt-channel--main">${baseHtmlClone}</span>
    </span>
  `;

  // Faint molten meniscus rim canvas tracing the liquid opening edge
  const rimCanvas = document.createElement('canvas');
  rimCanvas.className = 'title-liquid-rim';
  rimCanvas.setAttribute('aria-hidden', 'true');

  // Subtle mono cue beside the title
  const hint = document.createElement('span');
  hint.className = 'title-melt-hint';
  hint.setAttribute('aria-hidden', 'true');
  hint.textContent = isCoarsePointer() ? '[ tap to melt ]' : '[ hover to melt ]';

  stage.appendChild(baseLayer);
  stage.appendChild(crtLayer);
  stage.appendChild(rimCanvas);
  stage.appendChild(hint);

  // Insert stage right before tagline (leaving tagline & trailing break untouched!)
  const firstBreak = tagline.previousSibling;
  h1.insertBefore(stage, firstBreak && firstBreak.nodeName === 'BR' ? firstBreak : tagline);

  // Build SVG gooey metaball <mask> inside shared .fx-svg-defs
  const defs = document.querySelector('.fx-svg-defs defs');
  if (!defs) return;

  const maskId = 'title-liquid-mask';
  const filterId = 'title-liquid-goo';

  const filter = createSvgEl('filter', {
    id: filterId,
    x: '-25%',
    y: '-25%',
    width: '150%',
    height: '150%',
    'color-interpolation-filters': 'sRGB',
  });
  // Slight organic liquid wobble on perimeter
  filter.appendChild(
    createSvgEl('feTurbulence', {
      type: 'fractalNoise',
      baseFrequency: '0.022 0.036',
      numOctaves: '2',
      seed: '7',
      result: 'noise',
    }),
  );
  // Gooey metaball merge blur + hard-ish threshold alpha ramp
  filter.appendChild(
    createSvgEl('feGaussianBlur', {
      in: 'SourceGraphic',
      stdDeviation: '13',
      result: 'blur',
    }),
  );
  filter.appendChild(
    createSvgEl('feColorMatrix', {
      in: 'blur',
      mode: 'matrix',
      values: '1 0 0 0 0  0 1 0 0 0  0 0 1 0 0  0 0 0 24 -9.5',
      result: 'goo',
    }),
  );
  filter.appendChild(
    createSvgEl('feDisplacementMap', {
      in: 'goo',
      in2: 'noise',
      scale: '14',
      xChannelSelector: 'R',
      yChannelSelector: 'G',
    }),
  );

  const mask = createSvgEl('mask', {
    id: maskId,
    maskUnits: 'userSpaceOnUse',
    x: '0',
    y: '0',
    width: '800',
    height: '320',
  });
  const maskRect = createSvgEl('rect', { x: '0', y: '0', width: '800', height: '320', fill: '#000' });
  const blobGroup = createSvgEl('g', { filter: `url(#${filterId})` });

  const blobs = [];
  const blobEls = [];
  for (let i = 0; i < BLOB_COUNT; i += 1) {
    const el = createSvgEl('ellipse', {
      cx: '-200',
      cy: '-200',
      rx: '0',
      ry: '0',
      fill: '#fff',
    });
    blobGroup.appendChild(el);
    blobEls.push(el);
    blobs.push({
      x: -200,
      y: -200,
      vx: 0,
      vy: 0,
      r: 0,
      targetR: 0,
      angle: 0,
      sx: 1,
      sy: 1,
      life: 0,
      isSplash: false,
    });
  }

  mask.appendChild(maskRect);
  mask.appendChild(blobGroup);
  defs.appendChild(filter);
  defs.appendChild(mask);

  crtLayer.style.maskImage = `url(#${maskId})`;
  crtLayer.style.webkitMaskImage = `url(#${maskId})`;
  crtLayer.style.maskRepeat = 'no-repeat';
  crtLayer.style.webkitMaskRepeat = 'no-repeat';

  let width = 600;
  let height = 220;
  let dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rimCtx = rimCanvas.getContext('2d');

  const syncSize = () => {
    const rect = stage.getBoundingClientRect();
    width = Math.max(120, Math.round(rect.width));
    height = Math.max(80, Math.round(rect.height));
    mask.setAttribute('width', String(width));
    mask.setAttribute('height', String(height));
    maskRect.setAttribute('width', String(width));
    maskRect.setAttribute('height', String(height));
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    rimCanvas.width = Math.round(width * dpr);
    rimCanvas.height = Math.round(height * dpr);
    rimCtx?.setTransform(dpr, 0, 0, dpr, 0, 0);
  };
  syncSize();
  const resizeObserver = new ResizeObserver(syncSize);
  resizeObserver.observe(stage);

  let pointerActive = false;
  let pointerX = width * 0.5;
  let pointerY = height * 0.5;
  let prevPX = pointerX;
  let prevPY = pointerY;
  let rafId = 0;
  let lastTime = 0;
  let splashActive = false;
  let reducedToggleOn = false;
  let trailIdx = 1;
  let trailTimer = 0;

  const spawnDegaussRing = (x, y) => {
    if (isReducedMotion()) return;
    const ring = document.createElement('span');
    ring.className = 'title-degauss-ring';
    ring.style.left = `${x}px`;
    ring.style.top = `${y}px`;
    stage.appendChild(ring);
    window.setTimeout(() => ring.remove(), 700);
  };

  const triggerSplash = (x, y) => {
    stage.classList.add('has-interacted');
    stage.classList.add('is-revealed');

    if (isReducedMotion()) {
      reducedToggleOn = !reducedToggleOn;
      if (reducedToggleOn) {
        blobEls[0].setAttribute('cx', String(width * 0.5));
        blobEls[0].setAttribute('cy', String(height * 0.5));
        blobEls[0].setAttribute('rx', String(width * 0.65));
        blobEls[0].setAttribute('ry', String(height * 0.65));
        stage.classList.add('is-revealed');
      } else {
        blobEls[0].setAttribute('rx', '0');
        blobEls[0].setAttribute('ry', '0');
        stage.classList.remove('is-revealed');
      }
      return;
    }

    splashActive = true;
    spawnDegaussRing(x, y);

    // Burst organic liquid droplets radially across the whole title
    const count = Math.min(blobs.length, 9);
    for (let i = 0; i < count; i += 1) {
      const b = blobs[i];
      const ang = (Math.PI * 2 * i) / count + (Math.random() - 0.5) * 0.4;
      const spd = 2.6 + Math.random() * 4.4;
      b.x = x;
      b.y = y;
      b.vx = Math.cos(ang) * spd * 1.45;
      b.vy = Math.sin(ang) * spd * 0.72;
      b.r = 42 + Math.random() * 26;
      b.targetR = Math.max(width, height) * (i === 0 ? 0.56 : 0.25);
      b.life = 1.0;
      b.isSplash = true;
    }
    startLoop();
  };

  const drawRimHighlights = () => {
    if (!rimCtx) return;
    rimCtx.clearRect(0, 0, width, height);
    for (let i = 0; i < blobs.length; i += 1) {
      const b = blobs[i];
      if (b.r < 6) continue;
      rimCtx.save();
      rimCtx.translate(b.x, b.y);
      rimCtx.rotate(b.angle);
      rimCtx.scale(b.sx, b.sy);
      rimCtx.strokeStyle =
        i % 2 === 0
          ? `rgba(127, 255, 228, ${Math.min(0.42, b.r / 150)})`
          : `rgba(242, 193, 78, ${Math.min(0.28, b.r / 180)})`;
      rimCtx.lineWidth = 1.5;
      rimCtx.beginPath();
      rimCtx.arc(0, 0, Math.max(1, b.r * 0.86), 0, Math.PI * 2);
      rimCtx.stroke();
      rimCtx.restore();
    }
  };

  const step = (now) => {
    rafId = 0;
    const dt = lastTime ? Math.min(0.05, (now - lastTime) / 1000) : 0.016;
    lastTime = now;

    // Velocity-based stretching for head blob
    const mvx = pointerX - prevPX;
    const mvy = pointerY - prevPY;
    prevPX = pointerX;
    prevPY = pointerY;
    const speed = Math.hypot(mvx, mvy);

    const head = blobs[0];
    if (pointerActive && !head.isSplash) {
      head.x += (pointerX - head.x) * 0.22;
      head.y += (pointerY - head.y) * 0.22;
      const desiredR = 72 + Math.min(28, speed * 0.9);
      head.r += (desiredR - head.r) * 0.2;
      head.angle = speed > 0.8 ? Math.atan2(mvy, mvx) : head.angle;
      const stretch = 1 + Math.min(0.48, speed * 0.022);
      head.sx += (stretch - head.sx) * 0.22;
      head.sy += (1 / stretch - head.sy) * 0.22;
      head.life = 1;

      // Drop trailing organic droplets as cursor sweeps
      trailTimer += dt;
      if (speed > 2.4 && trailTimer > 0.028) {
        trailTimer = 0;
        const tBlob = blobs[trailIdx];
        trailIdx = trailIdx + 1 >= BLOB_COUNT ? 1 : trailIdx + 1;
        tBlob.x = head.x + (Math.random() - 0.5) * 18;
        tBlob.y = head.y + (Math.random() - 0.5) * 14;
        tBlob.vx = mvx * 0.06;
        tBlob.vy = mvy * 0.06;
        tBlob.r = 26 + Math.min(24, speed * 0.65);
        tBlob.angle = head.angle;
        tBlob.sx = 1.15;
        tBlob.sy = 0.88;
        tBlob.life = 1;
        tBlob.isSplash = false;
      }
    } else if (!pointerActive && !head.isSplash) {
      head.r *= Math.pow(0.08, dt); // softly ooze shut after exit
      head.sx += (1 - head.sx) * 0.14;
      head.sy += (1 - head.sy) * 0.14;
    }

    let maxRadius = 0;
    for (let i = 0; i < blobs.length; i += 1) {
      const b = blobs[i];
      if (b.isSplash) {
        b.x += b.vx;
        b.y += b.vy;
        b.vx *= 0.93;
        b.vy *= 0.93;
        b.life -= dt * 0.72;
        if (b.life > 0.45) {
          b.r += (b.targetR - b.r) * 0.16;
        } else {
          b.r *= Math.pow(0.03, dt);
        }
        if (b.life <= 0 || b.r < 1.5) {
          b.isSplash = false;
          b.r = 0;
        }
      } else if (i > 0) {
        b.x += b.vx;
        b.y += b.vy;
        b.vx *= 0.9;
        b.vy *= 0.9;
        b.life -= dt * 0.88;
        if (b.life < 0.7) {
          b.r *= Math.pow(0.11, dt);
        }
        if (b.r < 1) b.r = 0;
      }

      if (b.r > maxRadius) maxRadius = b.r;

      const el = blobEls[i];
      el.setAttribute('cx', b.x.toFixed(1));
      el.setAttribute('cy', b.y.toFixed(1));
      el.setAttribute('rx', (b.r * b.sx).toFixed(1));
      el.setAttribute('ry', (b.r * b.sy).toFixed(1));
      el.setAttribute(
        'transform',
        b.r > 2 ? `rotate(${((b.angle * 180) / Math.PI).toFixed(1)} ${b.x.toFixed(1)} ${b.y.toFixed(1)})` : '',
      );
    }

    drawRimHighlights();

    if (maxRadius > 1.8 || pointerActive) {
      stage.classList.add('is-revealed');
      rafId = window.requestAnimationFrame(step);
    } else {
      splashActive = false;
      stage.classList.remove('is-revealed');
      if (rimCtx) rimCtx.clearRect(0, 0, width, height);
    }
  };

  const startLoop = () => {
    if (!rafId && !isReducedMotion()) {
      lastTime = 0;
      rafId = window.requestAnimationFrame(step);
    }
  };

  const toLocal = (event) => {
    const rect = stage.getBoundingClientRect();
    return {
      x: Math.max(0, Math.min(width, event.clientX - rect.left)),
      y: Math.max(0, Math.min(height, event.clientY - rect.top)),
    };
  };

  stage.addEventListener('pointerenter', (event) => {
    if (isCoarsePointer() || isReducedMotion()) return;
    const p = toLocal(event);
    pointerX = p.x;
    pointerY = p.y;
    prevPX = p.x;
    prevPY = p.y;
    if (blobs[0].r < 4) {
      blobs[0].x = p.x;
      blobs[0].y = p.y;
    }
    pointerActive = true;
    stage.classList.add('has-interacted');
    startLoop();
  });

  stage.addEventListener('pointermove', (event) => {
    if (isCoarsePointer() || isReducedMotion()) return;
    const p = toLocal(event);
    pointerX = p.x;
    pointerY = p.y;
    if (!pointerActive) {
      pointerActive = true;
      prevPX = p.x;
      prevPY = p.y;
    }
    stage.classList.add('has-interacted');
    startLoop();
  });

  stage.addEventListener('pointerleave', () => {
    pointerActive = false;
    startLoop();
  });

  stage.addEventListener('click', (event) => {
    const p = toLocal(event);
    triggerSplash(p.x, p.y);
  });

  // Pause & reset cleanly if reduced motion activates dynamically
  onFxChange((next) => {
    if (next.reducedMotion && rafId) {
      window.cancelAnimationFrame(rafId);
      rafId = 0;
      rimCtx?.clearRect(0, 0, width, height);
    }
  });
}
