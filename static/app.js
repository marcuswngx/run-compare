import { clock, drawChart, movePlayhead } from './chart.js';

const $ = (q, root = document) => root.querySelector(q);
const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
const wait = ms => new Promise(done => setTimeout(done, ms));

async function api(path, options = {}) {
  if (options.json) {
    options = { ...options, body: JSON.stringify(options.json), headers: { 'Content-Type': 'application/json' } };
  }
  let res;
  try { res = await fetch('/api/' + path, options); }
  catch { throw new Error('The app has stopped. Start it again in Terminal.'); }
  const body = await res.json().catch(() => null);
  if (!res.ok) throw new Error(typeof body?.detail === 'string' ? body.detail : 'Something went wrong.');
  return body;
}

function say(text = '', error = false) {
  $('#status').textContent = text;
  $('#status').classList.toggle('error', error);
}

// ---------- one player ----------

class Player {
  constructor(side) {
    this.side = side;
    this.info = null;      // name, fps, frames, start, finish (points are frame numbers)
    this.frame = 0;        // the frame on screen, or being fetched
    this.load = 0;         // counts videos opened, so an old one can't finish late
    this.el = $(`.player[data-side=${side}]`);
    this.el.append($('#player').content.cloneNode(true));
    this.video = $('video', this.el);
    $('strong', this.el).textContent = `Run ${side.toUpperCase()}`;
    this.wire();
    this.empty();
  }

  get fps() { return this.info.fps; }
  get ready() { return !!this.info; }
  get trimmed() { return this.ready && this.info.start !== null && this.info.finish !== null; }
  get time() { return this.frame / this.fps; }

  wire() {
    const on = (q, type, fn) => $(q, this.el).addEventListener(type, fn);
    this.el.addEventListener('pointerdown', () => this.ready && activate(this));
    on('.back', 'click', e => step(this, e.shiftKey ? -10 : -1));
    on('.forward', 'click', e => step(this, e.shiftKey ? 10 : 1));
    on('.play', 'click', () => togglePlay(this));
    on('.set-start', 'click', () => setPoint(this, 'start'));
    on('.set-finish', 'click', () => setPoint(this, 'finish'));
    on('.choose', 'click', () => $('input', this.el).click());
    on('.replace', 'click', () => $('input', this.el).click());
    on('input', 'change', e => { const f = e.target.files[0]; e.target.value = ''; if (f) this.open(f); });
    this.el.addEventListener('dragover', e => { e.preventDefault(); this.el.classList.add('drop'); });
    this.el.addEventListener('dragleave', () => this.el.classList.remove('drop'));
    this.el.addEventListener('drop', e => {
      e.preventDefault();
      this.el.classList.remove('drop');
      if (e.dataTransfer.files[0]) this.open(e.dataTransfer.files[0]);
    });

    this.video.addEventListener('seeked', () => {
      this.seeking = false;
      if (this.wanted !== null) this.seekNow();
    });
    this.video.addEventListener('loadedmetadata', () => this.wanted !== null && this.seekNow());
    this.video.addEventListener('error', () => this.ready && say(`This browser can't play run ${this.side.toUpperCase()}.`, true));
    this.video.addEventListener('ended', () => playing === this && pause());
    const presented = (_, meta) => {
      this.shown = Math.round(meta.mediaTime * (this.info?.fps ?? 1));
      this.video.requestVideoFrameCallback(presented);
    };
    this.video.requestVideoFrameCallback(presented);

    const line = $('.timeline', this.el);
    const frameAt = x => {
      const box = line.getBoundingClientRect();
      return Math.round(clamp((x - box.left) / box.width, 0, 1) * (this.info.frames - 1));
    };
    drag(line, {
      start: () => pause(),
      move: e => scrub(this, frameAt(e.clientX)),
    });
    for (const point of ['start', 'finish']) {
      drag($('.mark.' + point, this.el), {
        start: e => { pause(); this.grab = e.clientX - this.x(this.info[point]); },
        move: e => {
          const f = frameAt(e.clientX - this.grab), { start, finish, frames } = this.info;
          this.info[point] = point === 'start' ? clamp(f, 0, (finish ?? frames) - 1) : clamp(f, (start ?? -1) + 1, frames - 1);
          this.seek(this.info[point]);
          pointsMoved(this, false);
        },
        end: moved => moved && pointsMoved(this, true),
      });
    }
  }

  x(frame) {
    const box = $('.timeline', this.el).getBoundingClientRect();
    return box.left + box.width * frame / (this.info.frames - 1);
  }

  empty(message = `Choose or drop the video of run ${this.side.toUpperCase()}`) {
    this.info = null;
    this.video.removeAttribute('src');
    this.video.load();
    this.el.classList.add('empty');
    this.el.classList.remove('active');
    $('.controls', this.el).hidden = $('.replace', this.el).hidden = this.video.hidden = true;
    $('.choose', this.el).hidden = false;
    $('.choose', this.el).textContent = message;
    $('.name', this.el).textContent = '';
  }

  async open(file) {
    const load = ++this.load;
    pause();
    say();
    this.empty('Opening');
    comparisonGone();
    try {
      const id = await fingerprint(file);
      if (load !== this.load) return;
      if (other(this).info?.id === id) throw new Error('That is the same video as the other run.');
      const q = '?name=' + encodeURIComponent(file.name);
      let status = await api(`videos/${id}`);
      if (status.state === 'missing') {
        await upload(`/api/videos/${id}${q}&size=${file.size}`, file,
          p => load === this.load && this.empty(`Copying ${Math.round(p * 100)}%`));
      }
      await this.show(id, load);
      if (load === this.load) saveSession();
    } catch (e) {
      if (load !== this.load) return;
      this.empty();
      say(e.message, true);
    }
  }

  async show(id, load = ++this.load) {
    let status;
    while ((status = await api('videos/' + id)).state === 'preparing') {
      if (load !== this.load) return;
      this.empty(`Preparing ${Math.round(status.progress * 100)}% (only needed once per video)`);
      await wait(400);
    }
    if (load !== this.load) return;
    if (status.state === 'error') throw new Error(status.error);
    if (status.state !== 'ready') return this.empty();
    if (other(this).info?.id === id) throw new Error('That is the same video as the other run.');
    this.info = status;
    this.seeking = false;
    this.wanted = null;
    this.video.src = `/api/videos/${id}/preview.mp4`;
    this.el.classList.remove('empty');
    $('.controls', this.el).hidden = $('.replace', this.el).hidden = this.video.hidden = false;
    $('.choose', this.el).hidden = true;
    $('.name', this.el).textContent = status.name;
    this.seek(status.start ?? 0);
    activate(this);
    this.renderPoints();
    updateStills();
    compareSoon();
  }

  /** Show one frame. Aims at its middle, so rounding can't land on a neighbour. */
  seek(frame) {
    this.frame = clamp(Math.round(frame), 0, this.info.frames - 1);
    this.wanted = this.frame;
    if (!this.seeking) this.seekNow();
    this.renderHead();
  }

  seekNow() {
    if (!this.video.readyState) return;  // loadedmetadata comes back here
    this.seeking = true;
    this.video.currentTime = (this.wanted + .5) / this.fps;
    this.wanted = null;
  }

  renderHead() {
    $('.head', this.el).style.left = 100 * this.frame / (this.info.frames - 1) + '%';
    $('.clock', this.el).textContent = clock(this.time);
    if (comparison && playing !== other(this) && active === this) movePlayhead(runTimeA());
  }

  renderPoints() {
    const { start, finish, frames } = this.info, pct = f => 100 * f / (frames - 1) + '%';
    for (const [name, frame] of [['start', start], ['finish', finish]]) {
      const mark = $('.mark.' + name, this.el);
      mark.hidden = frame === null;
      if (frame !== null) mark.style.left = pct(frame);
    }
    const run = $('.run', this.el);
    run.hidden = !this.trimmed;
    if (this.trimmed) { run.style.left = pct(start); run.style.width = pct(finish - start); }
    $('.time b', this.el).textContent = this.trimmed ? clock((finish - start) / this.fps) : 'not set';
  }
}

/** Same file, same id: that is how a video finds its saved points again. */
async function fingerprint(file) {
  const mb = 1 << 20;
  const parts = new Blob([String(file.size), file.slice(0, mb), file.slice(file.size >> 1, (file.size >> 1) + mb), file.slice(-mb)]);
  const hash = await crypto.subtle.digest('SHA-256', await parts.arrayBuffer());
  return [...new Uint8Array(hash)].map(b => b.toString(16).padStart(2, '0')).join('');
}

function upload(url, file, progress) {
  return new Promise((done, fail) => {
    const xhr = new XMLHttpRequest();
    xhr.open('PUT', url);
    xhr.upload.onprogress = e => progress(e.loaded / e.total);
    xhr.onload = () => xhr.status < 300 ? done() : fail(new Error('The video could not be copied. Is the disk full?'));
    xhr.onerror = () => fail(new Error('The video could not be copied. Is the app still running in Terminal?'));
    xhr.send(file);
  });
}

function drag(el, { start, move, end }) {
  el.addEventListener('pointerdown', e => {
    if (e.button !== 0) return;
    e.stopPropagation();
    e.preventDefault();
    const player = players.find(p => p.el.contains(el));
    if (player) activate(player);
    let moved = false;
    start?.(e);
    if (!el.classList.contains('mark')) move(e);
    el.setPointerCapture(e.pointerId);
    const onMove = ev => { moved = true; move(ev); };
    const stop = () => {
      el.removeEventListener('pointermove', onMove);
      el.removeEventListener('pointerup', stop);
      el.removeEventListener('pointercancel', stop);
      end?.(moved);
    };
    el.addEventListener('pointermove', onMove);
    el.addEventListener('pointerup', stop);
    el.addEventListener('pointercancel', stop);
  });
}

// ---------- moving and playing ----------

let active = null, playing = null, comparison = null;
const players = [];
const other = p => players[p === players[0] ? 1 : 0];

function activate(player) {
  active = player;
  for (const p of players) p.el.classList.toggle('active', p === player);
}

/** Frame steps move one video only, so a start or finish can be set without disturbing the other. */
function step(player, frames) {
  if (playing) pause();
  player.seek(player.frame + frames);
}

/** Everything else moves both to the same spot on track, once there is a comparison. */
function scrub(player, frame) {
  player.seek(frame);
  if (comparison) moveOther(player);
}

function moveOther(player) {
  const o = other(player);
  o.seek(matchingTime(player, player.time).time * o.fps);
}

function lookup(t, from, to) {
  let lo = 0, hi = from.length - 1;
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (from[mid] <= t) lo = mid; else hi = mid; }
  const span = from[hi] - from[lo];
  return to[lo] + (to[hi] - to[lo]) * (span > 0 ? clamp((t - from[lo]) / span, 0, 1) : 0);
}

/** Video time in the other run at the same spot on track. */
function matchingTime(player, t) {
  const isA = player === players[0], { a, b } = comparison;
  const [from, to] = isA ? [a, b] : [b, a];
  const run = t - player.info.start / player.fps, o = other(player);
  return {
    time: o.info.start / o.fps + lookup(run, from, to),
    inside: run >= 0 && run <= from.at(-1),
  };
}

/** Where we are on track, as run A's time since the start. */
function runTimeA() {
  const [a] = players;
  const t = active === a ? a.time : matchingTime(active, active.time).time;
  return clamp(t - a.info.start / a.fps, 0, comparison.a.at(-1));
}

function togglePlay(player) {
  if (playing) return pause();
  if (!player.ready) return;
  if (player.frame >= player.info.frames - 1) player.seek(0);
  playing = player;
  player.shown = player.frame;
  player.video.playbackRate = 1;
  player.video.play().catch(() => pause());
  if (comparison) moveOther(player);
  renderPlaying();
  requestAnimationFrame(follow);
}

function pause() {
  if (!playing) return;
  const player = playing;
  playing = null;
  for (const p of players) p.video.pause();
  scrub(player, player.shown);  // settle on the exact frame that was showing
  renderPlaying();
}

function renderPlaying() {
  for (const p of players) $('.play', p.el).textContent = playing && (p === playing || comparison) ? 'Pause' : 'Play';
}

/** While one video plays, speed the other up or down so both stay at the same spot. */
function follow() {
  if (!playing) return;
  requestAnimationFrame(follow);
  const lead = playing, o = other(lead);
  lead.frame = clamp(lead.shown, 0, lead.info.frames - 1);
  lead.renderHead();
  if (!comparison || !o.ready) return;
  const now = lead.video.currentTime, { time, inside } = matchingTime(lead, now);
  const slope = (matchingTime(lead, now + .15).time - matchingTime(lead, now - .15).time) / .3;
  const behind = time - o.video.currentTime;
  const rate = slope + behind * 2;
  if (Math.abs(behind) > .6 && !o.seeking) {
    o.seek(time * o.fps);
  } else if (!inside || rate < .1) {
    o.video.pause();
  } else {
    o.video.playbackRate = clamp(rate, .1, 4);
    if (o.video.paused && !o.seeking) o.video.play().catch(() => {});
  }
  o.frame = clamp(Math.floor(o.video.currentTime * o.fps), 0, o.info.frames - 1);
  o.renderHead();
}

addEventListener('keydown', e => {
  if (!active?.ready || e.metaKey || e.ctrlKey || e.altKey) return;
  const key = e.key.toLowerCase();
  if (key === ' ' && e.target.matches('button')) return;  // space presses a focused button
  const action = {
    arrowleft: () => step(active, e.shiftKey ? -10 : -1),
    arrowright: () => step(active, e.shiftKey ? 10 : 1),
    s: () => e.repeat || setPoint(active, 'start'),
    f: () => e.repeat || setPoint(active, 'finish'),
    ' ': () => e.repeat || togglePlay(active),
  }[key];
  if (!action) return;
  e.preventDefault();
  action();
});
// After a mouse click, give the keyboard back to the player.
addEventListener('click', e => e.detail && e.target.closest('button')?.blur());

// ---------- start and finish ----------

function setPoint(player, point) {
  const frame = playing === player ? player.shown : player.frame;
  const { start, finish } = player.info;
  if (point === 'start' ? finish !== null && frame >= finish : start !== null && frame <= start) {
    return say(point === 'start' ? 'The start has to be before the finish.' : 'The finish has to be after the start.', true);
  }
  if (player.info[point] === frame) return;
  player.info[point] = frame;
  pointsMoved(player, true);
}

function pointsMoved(player, finished) {
  player.renderPoints();
  updateStills();
  comparisonGone();
  if (!finished) return;
  const { id, start, finish } = player.info;
  // One save after the other, so the last one always wins.
  player.saving = (player.saving ?? Promise.resolve())
    .then(() => api(`videos/${id}/points`, { method: 'PUT', json: { start, finish } }))
    .catch(e => say(e.message, true));
  compareSoon();
}

const stillTimers = {};
function updateStills() {
  $('.stills').hidden = !players.some(p => p.ready && (p.info.start !== null || p.info.finish !== null));
  for (const p of players) for (const point of ['start', 'finish']) {
    const img = $(`[data-still=${p.side}-${point}]`), frame = p.info?.[point] ?? null;
    const src = frame === null ? '' : `/api/videos/${p.info.id}/frames/${frame}.jpg`;
    clearTimeout(stillTimers[img.dataset.still]);
    if (!src) img.removeAttribute('src');
    else if (img.getAttribute('src') !== src) stillTimers[img.dataset.still] = setTimeout(() => { img.src = src; }, 120);
  }
}

// ---------- comparing ----------

let request = 0, compareTimer;

function comparisonGone() {
  request++;
  clearTimeout(compareTimer);
  comparison = null;
  $('#comparison').classList.add('stale');
  if (!players.every(p => p.trimmed)) $('#comparison').hidden = true;
  if (playing) for (const p of players) if (p !== playing) p.video.pause();
  renderPlaying();
}

function compareSoon() {
  comparisonGone();
  if (!players.every(p => p.ready)) return say();
  const todo = players.flatMap(p => ['start', 'finish'].filter(k => p.info[k] === null).map(k => `the ${k} of run ${p.side.toUpperCase()}`));
  if (todo.length) return say(`Still to set: ${todo.join(', ')}.`);
  say('Comparing');
  compareTimer = setTimeout(compare, 350);
}

async function compare() {
  const mine = ++request, [a, b] = players;
  try {
    await Promise.all(players.map(p => p.saving));
    for (;;) {
      if (mine !== request) return;
      const r = await api(`compare?a=${a.info.id}&b=${b.info.id}`);
      if (mine !== request) return;
      if (r.state === 'failed') throw new Error(r.message);
      if (r.state === 'done') { comparison = { a: r.time_a, b: r.time_b }; break; }
      say(r.message);
      await wait(200);
    }
  } catch (e) {
    if (mine === request) say(e.message, true);
    return;
  }
  const gap = comparison.b.at(-1) - comparison.a.at(-1);
  say(Math.abs(gap) < .005 ? 'Both runs took the same time.' : `Run ${gap > 0 ? 'A' : 'B'} is faster by ${Math.abs(gap).toFixed(2)} s.`);
  $('#comparison').hidden = false;
  $('#comparison').classList.remove('stale');
  renderPlaying();
  renderComparison();
}

// ---------- sectors ----------

const MAX_SECTORS = 10;
let session = { a: null, b: null, sectors: {} };
const pairKey = () => players.map(p => p.info.id).join(' ');

// Markers are kept in run A's video time, so they stay on the same bit of track when a start moves.
const startA = () => players[0].info.start / players[0].fps;
const sectorTimes = () => (session.sectors[pairKey()] ?? []).map(t => t - startA())
  .filter(t => t > 0 && t < comparison.a.at(-1)).sort((x, y) => x - y);

function changeSectors(times, save = true) {
  session.sectors[pairKey()] = times.map(t => t + startA());
  renderComparison();
  if (save) saveSession();
}

function saveSession() {
  session.a = players[0].info?.id ?? session.a;
  session.b = players[1].info?.id ?? session.b;
  api('session', { method: 'PUT', json: session }).catch(e => say(e.message, true));
}

$('#add-sector').addEventListener('click', () => {
  const t = runTimeA(), times = sectorTimes();
  if (t < .1 || t > comparison.a.at(-1) - .1) return say('Move to a spot between the start and the finish first.', true);
  if (times.length < MAX_SECTORS && !times.some(s => Math.abs(s - t) < .1)) changeSectors([...times, t]);
});

function renderComparison() {
  if (!comparison) return;
  const times = sectorTimes(), { a, b } = comparison, end = a.at(-1);
  $('#add-sector').disabled = times.length >= MAX_SECTORS;
  drawChart($('#chart'), {
    a, b, times,
    jump: t => { pause(); activate(players[0]); scrub(players[0], Math.round((startA() + t) * players[0].fps)); },
    moveSector: (i, t, done) => {
      const next = [...times];
      next[i] = clamp(t, .1, end - .1);
      session.sectors[pairKey()] = next.map(x => x + startA());
      if (done) { renderComparison(); saveSession(); } else renderTable([...next].sort((x, y) => x - y));
    },
    removeSector: i => changeSectors(times.filter((_, k) => k !== i)),
  });
  movePlayhead(runTimeA());
  renderTable(times);
}

function renderTable(times) {
  const { a, b } = comparison, cuts = [0, ...times, a.at(-1)];
  const rows = cuts.slice(1).map((t, i) => [`${i + 1}`, t - cuts[i], lookup(t, a, b) - lookup(cuts[i], a, b)]);
  if (rows.length > 1) rows.push(['Whole run', a.at(-1), b.at(-1)]);
  else rows[0][0] = 'Whole run';
  $('#sectors tbody').replaceChildren(...rows.map(([name, ta, tb]) => {
    const tr = document.createElement('tr'), d = tb - ta;
    const diff = Math.abs(d) < .005 ? 'level' : `${d > 0 ? 'A' : 'B'} faster by ${Math.abs(d).toFixed(2)} s`;
    for (const text of [name, clock(ta), clock(tb), diff]) tr.insertCell().textContent = text;
    return tr;
  }));
}

addEventListener('resize', () => renderComparison());

// ---------- start ----------

players.push(new Player('a'), new Player('b'));
try {
  session = await api('session');
  for (const p of players) {
    if (session[p.side]) await p.show(session[p.side]);
  }
  if (players[0].ready) activate(players[0]);
} catch (e) {
  say(e.message, true);
}
