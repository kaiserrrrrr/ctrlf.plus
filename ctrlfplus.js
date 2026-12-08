/* ctrlfplus.js v1.1.0
 * ===================
 * Semantic page search bookmarklet. Works on HTML pages and on plain-text
 * files that Chrome displays as text (.txt, .md, .json, .csv, code files).
 * Project: https://github.com/kaiserrrrrr/ctrlf.plus
 */

import { pipeline, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.0';

const CONFIG = Object.freeze({
  model: 'Kaiserrrrrr/ctrlfplus',
  revision: 'main',
  queryPrefix: 'Represent this sentence for searching relevant passages: ',
  blockSelector: 'p, li, h1, h2, h3, blockquote, td, pre',
  minChars: 35,
  maxPassages: 1000,
  maxCharsPerPassage: 1500,
  embedBatchSize: 16,
  maxHits: 5,
  maxWordRangesPerHit: 50,
  minScore: 0.5,
  keywordWeight: 0.12,
  phraseBonus: 0.1,
  debounceMs: 200,
  debug: false,
});

env.allowLocalModels = false;
env.useWasmCache = true;

const HOST_ID = 'tfjs-semantic-host';
const PAGE_STYLE_ID = 'tfjs-sf-page-style';
const DEFAULT_STATUS = 'Type a topic, question or phrase.';
const SKIP_SELECTOR = 'script, style, noscript, nav, [aria-hidden="true"]';
const REDUCED_MOTION = matchMedia('(prefers-reduced-motion: reduce)');
const hasHighlights = typeof CSS !== 'undefined' && 'highlights' in CSS;
const HL = { hit: 'sf-hit', active: 'sf-active', word: 'sf-word' };

const STOP_WORDS = new Set([
  'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'do', 'does', 'for', 'from', 'how',
  'i', 'in', 'is', 'it', 'its', 'me', 'my', 'of', 'on', 'or', 'the', 'to', 'we', 'what',
  'when', 'where', 'which', 'who', 'why', 'with', 'you',
]);

const PAGE_CSS = `
::highlight(${HL.hit}) { background-color: rgba(26, 115, 232, .14); }
::highlight(${HL.active}) { background-color: rgba(26, 115, 232, .32); }
::highlight(${HL.word}) { background-color: #fdd663; color: #202124; }
@media (prefers-color-scheme: dark) {
  ::highlight(${HL.hit}) { background-color: rgba(138, 180, 248, .16); }
  ::highlight(${HL.active}) { background-color: rgba(138, 180, 248, .34); }
  ::highlight(${HL.word}) { background-color: #5c4a00; color: #e8eaed; }
}`;

const PANEL_CSS = `
:host { all: initial; color-scheme: light dark; }
[hidden] { display: none !important; }

.wrap {
  position: fixed; top: 16px; right: 16px; z-index: 2147483647;
  width: min(440px, calc(100vw - 32px));
  font: 400 14px/20px "Google Sans", Roboto, "Segoe UI", system-ui, sans-serif;
  -webkit-font-smoothing: antialiased;
}

.panel {
  --surface: #ffffff;
  --hover: rgba(32, 33, 36, .08);
  --outline: #dadce0;
  --text: #202124;
  --muted: #5f6368;
  --primary: #1a73e8;
  background: var(--surface);
  color: var(--text);
  border-radius: 16px;
  overflow: hidden;
  box-shadow: 0 1px 2px rgba(60, 64, 67, .30), 0 2px 6px 2px rgba(60, 64, 67, .15);
  animation: enter .18s cubic-bezier(.2, 0, 0, 1);
}
@media (prefers-color-scheme: dark) {
  .panel {
    --surface: #292a2d;
    --hover: rgba(232, 234, 237, .08);
    --outline: #5f6368;
    --text: #e8eaed;
    --muted: #9aa0a6;
    --primary: #8ab4f8;
    box-shadow: 0 1px 3px rgba(0, 0, 0, .5), 0 4px 8px 3px rgba(0, 0, 0, .25);
  }
}

.row { display: flex; align-items: center; gap: 4px; padding: 8px 8px 8px 16px; }
.icon { flex: none; width: 20px; height: 20px; margin-right: 8px; fill: var(--muted); }
.row:focus-within .icon { fill: var(--primary); }

input {
  flex: 1; min-width: 0; height: 36px; padding: 0;
  border: 0; outline: none; background: transparent;
  color: var(--text); font: inherit; font-size: 16px;
}
input::placeholder { color: var(--muted); opacity: 1; }

.count {
  padding: 0 6px; color: var(--muted); font-size: 13px; white-space: nowrap;
  font-variant-numeric: tabular-nums;
}

.btn {
  flex: none; width: 36px; height: 36px; padding: 0; border: 0; border-radius: 50%;
  display: grid; place-items: center; background: none; color: var(--muted); cursor: pointer;
}
.btn svg { width: 20px; height: 20px; fill: currentColor; }
.btn:hover:not(:disabled) { background: var(--hover); color: var(--text); }
.btn:disabled { opacity: .38; cursor: default; }
.btn:focus-visible { outline: 2px solid var(--primary); outline-offset: 2px; }

.status { padding: 0 16px; color: var(--muted); font-size: 12px; line-height: 16px; }
.status:not(:empty) { padding-bottom: 10px; }

.bar { height: 2px; background: var(--outline); opacity: 0; transition: opacity .2s; }
.bar.on { opacity: 1; }
.bar i { display: block; height: 100%; width: 0; background: var(--primary); transition: width .2s ease; }

@keyframes enter { from { opacity: 0; transform: translateY(-6px); } to { opacity: 1; transform: none; } }

@media (prefers-reduced-motion: reduce) {
  .panel { animation: none; }
  .bar, .bar i { transition: none; }
}
@media (max-width: 520px) {
  .wrap { top: auto; right: 12px; bottom: 12px; left: 12px; width: auto; }
}`;

const PANEL_HTML = `
<div class="wrap" role="search" hidden>
  <div class="panel">
    <div class="row">
      <svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M15.5 14h-.79l-.28-.27A6.47 6.47 0 0 0 16 9.5 6.5 6.5 0 1 0 9.5 16c1.61 0 3.09-.59 4.23-1.57l.27.28v.79l5 4.99L20.49 19l-4.99-5zm-6 0C7.01 14 5 11.99 5 9.5S7.01 5 9.5 5 14 7.01 14 9.5 11.99 14 9.5 14z"/></svg>
      <input type="text" placeholder="Find by meaning" aria-label="Find by meaning on this page" autocomplete="off" spellcheck="false">
      <span class="count" aria-live="polite"></span>
      <button class="btn" data-act="prev" aria-label="Previous match" title="Previous match (Shift+Enter)" disabled><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7.41 15.41 12 10.83l4.59 4.58L18 14l-6-6-6 6z"/></svg></button>
      <button class="btn" data-act="next" aria-label="Next match" title="Next match (Enter)" disabled><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7.41 8.59 12 13.17l4.59-4.58L18 10l-6 6-6-6z"/></svg></button>
      <button class="btn" data-act="close" aria-label="Close" title="Close (Esc)"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M19 6.41 17.59 5 12 10.59 6.41 5 5 6.41 10.59 12 5 17.59 6.41 19 12 13.41 17.59 19 19 17.59 13.41 12z"/></svg></button>
    </div>
    <div class="status" aria-live="polite"></div>
    <div class="bar"><i></i></div>
  </div>
</div>`;

/* ---------- Helpers ---------- */

const dot = (a, b) => {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
  return sum;
};

const squash = s => (s || '').replace(/\s+/g, ' ').trim();

const escapeRe = s => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

const BEFORE = '(?<![\\p{L}\\p{N}])';
const AFTER = '(?![\\p{L}\\p{N}])';

function parseQuery(query) {
  const words = query
    .split(/\s+/)
    .map(w => w.replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, ''))
    .filter(w => w.length > 1 && !STOP_WORDS.has(w.toLowerCase()));

  if (words.length === 0) return null;

  const unique = [...new Set(words.map(w => w.toLowerCase()))];
  return {
    tokens: unique,
    tokenTests: unique.map(t => new RegExp(BEFORE + escapeRe(t) + AFTER, 'iu')),
    phraseTest: words.length > 1
      ? new RegExp(BEFORE + words.map(escapeRe).join('\\s+') + AFTER, 'iu')
      : null,
    wordPattern: new RegExp(BEFORE + '(?:' + unique.map(escapeRe).join('|') + ')' + AFTER, 'giu'),
  };
}

function scorePassage(passage, queryVector, q) {
  const semantic = dot(queryVector, passage.vector);
  let matched = 0;
  let phrase = false;

  if (q) {
    matched = q.tokenTests.reduce((n, re) => n + (re.test(passage.text) ? 1 : 0), 0);
    phrase = q.phraseTest ? q.phraseTest.test(passage.text) : false;
  }

  const keyword = q ? (matched / q.tokens.length) * CONFIG.keywordWeight : 0;
  return {
    semantic,
    matched,
    score: semantic + keyword + (phrase ? CONFIG.phraseBonus : 0),
  };
}

function chunkPre(pre) {
  const full = pre.textContent;
  const max = CONFIG.maxCharsPerPassage;

  const paragraphs = [];
  const breaks = /\n\s*\n/g;
  let start = 0;
  for (let m = breaks.exec(full); m; m = breaks.exec(full)) {
    paragraphs.push([start, m.index]);
    start = m.index + m[0].length;
  }
  paragraphs.push([start, full.length]);

  const pieces = [];
  for (const [s, e] of paragraphs) {
    for (let i = s; i < e; i += max) pieces.push([i, Math.min(i + max, e)]);
  }

  const chunks = [];
  let current = null;
  for (const [s, e] of pieces) {
    if (current && e - current[0] <= max) {
      current[1] = e;
    } else {
      if (current) chunks.push(current);
      current = [s, e];
    }
  }
  if (current) chunks.push(current);

  return chunks
    .map(([s, e]) => ({ root: pre, start: s, end: e, text: full.slice(s, e).trim() }))
    .filter(p => p.text.length >= CONFIG.minChars);
}

function rangeFromOffsets(root, start, end) {
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  const range = document.createRange();
  let pos = 0;
  let startSet = false;

  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    const len = node.data.length;
    if (!startSet && start < pos + len) {
      range.setStart(node, start - pos);
      startSet = true;
    }
    if (startSet && end <= pos + len) {
      range.setEnd(node, end - pos);
      return range;
    }
    pos += len;
  }
  return null;
}

function passageRange(passage) {
  if (passage.start == null) {
    const range = document.createRange();
    range.selectNodeContents(passage.root);
    return range;
  }
  return rangeFromOffsets(passage.root, passage.start, passage.end);
}

function wordRanges(passage, q) {
  if (!q) return [];
  const root = passage.root;
  const full = root.textContent;
  const from = passage.start ?? 0;
  const to = passage.end ?? full.length;
  const slice = full.slice(from, to);

  const ranges = [];
  for (const m of slice.matchAll(q.wordPattern)) {
    const range = rangeFromOffsets(root, from + m.index, from + m.index + m[0].length);
    if (range) ranges.push(range);
    if (ranges.length >= CONFIG.maxWordRangesPerHit) break;
  }
  return ranges;
}

/* ---------- Application ---------- */

function init() {
  if (!hasHighlights) console.warn('[Semantic Page Finder] Highlighting needs Chrome 105 or newer.');

  const state = {
    extractor: null,
    job: null,
    indexed: false,
    passages: [],
    hits: [],
    active: -1,
    seq: 0,
    timer: 0,
  };
  let host, root, ui;

  /* ---------- UI ---------- */

  function injectPageStyle() {
    if (document.getElementById(PAGE_STYLE_ID)) return;
    const style = document.createElement('style');
    style.id = PAGE_STYLE_ID;
    style.textContent = PAGE_CSS;
    document.documentElement.appendChild(style);
  }

  function mount() {
    injectPageStyle();
    host = document.createElement('div');
    host.id = HOST_ID;
    host.style.all = 'initial';
    document.documentElement.appendChild(host);

    root = host.attachShadow({ mode: 'open' });
    root.innerHTML = `<style>${PANEL_CSS}</style>${PANEL_HTML}`;

    const $ = sel => root.querySelector(sel);
    ui = {
      wrap: $('.wrap'),
      input: $('input'),
      count: $('.count'),
      status: $('.status'),
      bar: $('.bar'),
      fill: $('.bar i'),
      prev: $('[data-act="prev"]'),
      next: $('[data-act="next"]'),
      close: $('[data-act="close"]'),
    };

    ui.input.addEventListener('input', () => {
      clearTimeout(state.timer);
      state.timer = setTimeout(() => {
        search(ui.input.value).catch(err => console.error('[Semantic Page Finder]', err));
      }, CONFIG.debounceMs);
    });

    ui.input.addEventListener('keydown', e => {
      e.stopPropagation();
      if (e.key === 'Enter') {
        e.preventDefault();
        step(e.shiftKey ? -1 : 1);
      } else if (e.key === 'Escape') {
        hide();
      }
    });
    ['keyup', 'keypress'].forEach(type =>
      ui.input.addEventListener(type, e => e.stopPropagation())
    );

    ui.prev.addEventListener('click', () => step(-1));
    ui.next.addEventListener('click', () => step(1));
    ui.close.addEventListener('click', hide);
  }

  function setStatus(text, progress = null) {
    ui.status.textContent = text;
    ui.bar.classList.toggle('on', progress !== null);
    ui.fill.style.width = progress === null ? '0%' : `${Math.round(progress * 100)}%`;
  }

  function updateNav() {
    const empty = state.hits.length === 0;
    ui.prev.disabled = empty;
    ui.next.disabled = empty;
    if (empty) ui.count.textContent = '';
  }

  /* ---------- Model ---------- */

  async function getExtractor() {
    if (!state.extractor) {
      state.extractor = await pipeline('feature-extraction', CONFIG.model, {
        dtype: 'q8',
        revision: CONFIG.revision,
        progress_callback: p => {
          if (p.status === 'progress') {
            setStatus(`Downloading model… ${Math.round(p.progress)}%`, p.progress / 100);
          }
        },
      });
    }
    return state.extractor;
  }

  /* ---------- Indexing ---------- */

  function collectPassages() {
    const elements = [...document.querySelectorAll(CONFIG.blockSelector)]
      .filter(el =>
        !host.contains(el) &&
        !el.closest(SKIP_SELECTOR) &&
        el.getClientRects().length > 0 // skip hidden elements
      );

    // Keep only innermost elements, so <li><p>…</p></li> is read once, not twice.
    const innermost = elements.filter(el => !elements.some(o => o !== el && el.contains(o)));

    const passages = [];
    for (const el of innermost) {
      if (el.tagName === 'PRE') {
        passages.push(...chunkPre(el));
      } else {
        const text = squash(el.innerText).slice(0, CONFIG.maxCharsPerPassage);
        if (text.length >= CONFIG.minChars) {
          passages.push({ root: el, start: null, end: null, text, vector: null });
        }
      }
    }
    return passages.slice(0, CONFIG.maxPassages);
  }

  async function build() {
    try {
      setStatus('Loading model…');
      const extractor = await getExtractor();

      setStatus('Reading the page…');
      state.passages = collectPassages();
      const total = state.passages.length;
      if (total === 0) {
        setStatus(document.contentType === 'application/pdf'
          ? "PDF text can't be read from this page yet."
          : 'No readable text found on this page.');
        return;
      }

      for (let i = 0; i < total; i += CONFIG.embedBatchSize) {
        const batch = state.passages.slice(i, i + CONFIG.embedBatchSize);
        const output = await extractor(batch.map(p => p.text), { pooling: 'cls', normalize: true });
        const vectors = output.tolist();
        batch.forEach((p, j) => { p.vector = vectors[j]; });

        const done = Math.min(i + batch.length, total);
        setStatus(`Indexing ${done} of ${total} passages`, done / total);
      }

      state.indexed = true;
      setStatus(`Indexed ${total} passages.`);
    } catch (err) {
      console.error('[Semantic Page Finder]', err);
      setStatus(`Could not load the search model: ${err?.message ?? err}`);
    }
  }

  function indexPage() {
    if (!state.indexed && !state.job) {
      state.job = build().finally(() => { state.job = null; });
    }
    return state.job;
  }

  /* ---------- Search ---------- */

  async function search(raw) {
    const query = raw.trim();
    const seq = ++state.seq;
    clearHits();

    if (!query) {
      setStatus(DEFAULT_STATUS);
      return;
    }

    await indexPage();
    if (!state.indexed || seq !== state.seq) return;

    const output = await state.extractor(CONFIG.queryPrefix + query, { pooling: 'cls', normalize: true });
    const [queryVector] = output.tolist();
    if (seq !== state.seq) return;

    const q = parseQuery(query);
    const all = state.passages.map(passage => ({ passage, ...scorePassage(passage, queryVector, q) }));

    if (CONFIG.debug) {
      console.table(
        [...all]
          .sort((a, b) => b.score - a.score)
          .slice(0, 8)
          .map(h => ({
            score: +h.score.toFixed(3),
            semantic: +h.semantic.toFixed(3),
            exactWords: h.matched,
            text: h.passage.text.slice(0, 70),
          }))
      );
    }

    const hits = all
      .filter(h => h.semantic >= CONFIG.minScore || h.matched > 0)
      .sort((a, b) => b.score - a.score)
      .slice(0, CONFIG.maxHits);

    showHits(hits, q);
  }

  function showHits(hits, q) {
    state.hits = hits.map(h => ({
      ...h,
      range: passageRange(h.passage),
      words: wordRanges(h.passage, q),
    }));

    if (state.hits.length === 0) {
      setStatus('No close matches. Try different wording.');
      updateNav();
      return;
    }
    paint();
    activate(0);
  }

  function paint() {
    if (!hasHighlights) return;
    CSS.highlights.set(HL.hit, new Highlight(...state.hits.map(h => h.range).filter(Boolean)));
    CSS.highlights.set(HL.word, new Highlight(...state.hits.flatMap(h => h.words)));
    paintActive();
  }

  function paintActive() {
    if (!hasHighlights) return;
    const range = state.hits[state.active]?.range;
    if (range) CSS.highlights.set(HL.active, new Highlight(range));
    else CSS.highlights.delete(HL.active);
  }

  function scrollToRange(range) {
    if (!range) return;
    const rect = range.getBoundingClientRect();
    const top = window.scrollY + rect.top + rect.height / 2 - window.innerHeight / 2;
    window.scrollTo({ top, behavior: REDUCED_MOTION.matches ? 'auto' : 'smooth' });
  }

  function activate(i) {
    state.active = i;
    const hit = state.hits[i];
    paintActive();
    scrollToRange(hit.range);

    ui.count.textContent = `${i + 1} of ${state.hits.length}`;
    const pct = Math.min(100, Math.round(hit.score * 100));
    const exact = hit.matched ? ` · ${hit.matched} exact ${hit.matched === 1 ? 'word' : 'words'}` : '';
    setStatus(`Relevance ${pct}%${exact}`);
    updateNav();
  }

  function step(delta) {
    if (state.hits.length === 0) return;
    activate((state.active + delta + state.hits.length) % state.hits.length);
  }

  function clearHits() {
    if (hasHighlights) Object.values(HL).forEach(name => CSS.highlights.delete(name));
    state.hits = [];
    state.active = -1;
    if (ui) updateNav();
  }

  /* ---------- Lifecycle ---------- */

  function show() {
    ui.wrap.hidden = false;
    ui.input.focus();
    ui.input.select();
    indexPage();
  }

  function hide() {
    ui.wrap.hidden = true;
    clearHits();
  }

  function toggle() {
    if (ui.wrap.hidden) show();
    else hide();
  }

  function destroy() {
    clearHits();
    host.remove();
    document.getElementById(PAGE_STYLE_ID)?.remove();
    delete window.__sf;
  }

  mount();
  window.__sf = { toggle, destroy };
  show();
}

if (!window.__sf) init();