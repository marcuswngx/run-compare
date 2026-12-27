export const clock = (t, digits = 2) => {
  const unit = 10 ** digits, n = Math.round(t * unit);
  return `${Math.floor(n / unit / 60)}:${((n % (60 * unit)) / unit).toFixed(digits).padStart(digits ? 3 + digits : 2, '0')}`;
};

const NS = 'http://www.w3.org/2000/svg';
const H = 250, TOP = 26, BOTTOM = 24, LEFT = 44, RIGHT = 60;
let view = null;

const el = (tag, attrs = {}, text) => {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
};
const niceStep = (span, count, steps) => steps.find(s => span / s <= count) ?? steps.at(-1);
const signed = v => (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v).toFixed(1);

/** Gap over run A's time. Above zero, A got there first. */
export function drawChart(box, { a, b, times, jump, moveSector, removeSector }) {
  const W = Math.max(box.clientWidth, 320), end = a.at(-1), gap = a.map((t, i) => b[i] - t);
  let lo = Math.min(...gap, -.25), hi = Math.max(...gap, .25);
  const pad = (hi - lo) * .1;
  lo -= pad; hi += pad;
  const x = t => LEFT + (W - LEFT - RIGHT) * t / end, y = g => TOP + (H - TOP - BOTTOM) * (hi - g) / (hi - lo);
  const timeAt = e => Math.min(Math.max((e.clientX - svg.getBoundingClientRect().left - LEFT) / (W - LEFT - RIGHT), 0), 1) * end;

  const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, height: H, role: 'img', 'aria-label': 'Time gap between the runs along the track' });
  const defs = el('defs');
  for (const [id, top, height] of [['above', 0, y(0)], ['below', y(0), H - y(0)]]) {
    const clip = el('clipPath', { id });
    clip.append(el('rect', { x: 0, y: top, width: W, height }));
    defs.append(clip);
  }
  svg.append(defs);

  const stepY = niceStep(hi - lo, 5, [.1, .2, .5, 1, 2, 5, 10, 20, 60]);
  for (let g = Math.ceil(lo / stepY) * stepY; g <= hi; g += stepY) {
    svg.append(el('line', { x1: LEFT, x2: W - RIGHT, y1: y(g), y2: y(g), stroke: '#ececec' }),
      el('text', { x: LEFT - 8, y: y(g) + 4, 'text-anchor': 'end' }, signed(Math.abs(g) < 1e-9 ? 0 : g)));
  }
  const stepX = niceStep(end, (W - LEFT - RIGHT) / 70, [1, 2, 5, 10, 15, 30, 60, 120, 300, 600]);
  for (let t = 0; t <= end; t += stepX) svg.append(el('text', { x: x(t), y: H - 6, 'text-anchor': 'middle' }, clock(t, 0)));

  const line = 'M' + a.map((t, i) => `${x(t).toFixed(1)},${y(gap[i]).toFixed(1)}`).join('L');
  const area = `${line}L${x(end)},${y(0)}L${x(0)},${y(0)}Z`;
  svg.append(
    el('path', { d: area, fill: '#2a78d6', 'fill-opacity': .2, 'clip-path': 'url(#above)' }),
    el('path', { d: area, fill: '#e34948', 'fill-opacity': .2, 'clip-path': 'url(#below)' }),
    el('line', { x1: LEFT, x2: W - RIGHT, y1: y(0), y2: y(0), stroke: '#6b6b6b' }),
    el('path', { d: line, fill: 'none', stroke: '#1f1f1f', 'stroke-width': 2, 'stroke-linejoin': 'round' }),
    el('text', { x: x(end) + 6, y: y(gap.at(-1)) + 4, style: 'fill:#1f1f1f;font-weight:600' }, signed(gap.at(-1)) + ' s'),
    el('text', { x: LEFT + 6, y: TOP + 8 }, 'A ahead'), el('text', { x: LEFT + 6, y: H - BOTTOM - 6 }, 'B ahead'));

  const head = el('line', { y1: TOP, y2: H - BOTTOM, stroke: '#e34948', 'stroke-width': 2 });
  const hover = el('line', { y1: TOP, y2: H - BOTTOM, stroke: '#9a9a9a', visibility: 'hidden' });
  svg.append(hover, head);

  const tip = document.createElement('div');
  tip.className = 'tip';
  tip.hidden = true;
  const point = e => {
    const t = timeAt(e), g = gap[Math.round(t / end * (gap.length - 1))];
    hover.setAttribute('x1', x(t)); hover.setAttribute('x2', x(t));
    hover.setAttribute('visibility', 'visible');
    tip.textContent = `${clock(t, 1)}  ${Math.abs(g) < .05 ? 'level' : `${g > 0 ? 'A' : 'B'} ahead by ${Math.abs(g).toFixed(1)} s`}`;
    tip.hidden = false;
    tip.style.left = Math.min(Math.max(x(t) - tip.offsetWidth / 2, 0), W - tip.offsetWidth) + 'px';
  };
  svg.addEventListener('pointermove', point);
  svg.addEventListener('pointerleave', () => { tip.hidden = true; hover.setAttribute('visibility', 'hidden'); });
  svg.addEventListener('pointerdown', e => {
    if (e.button !== 0) return;
    e.preventDefault();
    svg.setPointerCapture(e.pointerId);
    jump(timeAt(e));
    const move = ev => jump(timeAt(ev));
    svg.addEventListener('pointermove', move);
    svg.addEventListener('lostpointercapture', () => svg.removeEventListener('pointermove', move), { once: true });
  });

  times.forEach((t, i) => {
    const g = el('g', { class: 'sector', transform: `translate(${x(t)},0)` });
    g.append(el('title', {}, 'Drag to move. Double-click to remove.'),
      el('line', { y1: 20, y2: H - BOTTOM, stroke: '#1f1f1f', 'stroke-dasharray': '4 3' }),
      el('rect', { x: -7, y: 0, width: 14, height: H - BOTTOM, fill: 'transparent' }),
      el('rect', { x: -10, y: 1, width: 20, height: 19, rx: 4, fill: '#1f1f1f' }),
      el('text', { x: 0, y: 15, 'text-anchor': 'middle' }, i + 1));
    g.addEventListener('dblclick', () => removeSector(i));
    g.addEventListener('pointerdown', e => {
      if (e.button !== 0) return;
      e.stopPropagation();
      e.preventDefault();
      g.setPointerCapture(e.pointerId);
      let at = null;
      const move = ev => {
        at = Math.min(Math.max(timeAt(ev), .1), end - .1);
        g.setAttribute('transform', `translate(${x(at)},0)`);
        moveSector(i, at, false);
      };
      g.addEventListener('pointermove', move);
      g.addEventListener('lostpointercapture', () => {
        g.removeEventListener('pointermove', move);
        if (at !== null) moveSector(i, at, true);
      }, { once: true });
    });
    svg.append(g);
  });

  box.replaceChildren(svg, tip);
  view = { head, x };
}

export function movePlayhead(t) {
  view?.head.setAttribute('x1', view.x(t));
  view?.head.setAttribute('x2', view.x(t));
}
