/* ctrlfplus.js v1.0.0
 * ================
 * An AI client-side semantic page search bookmarklet
 * Project: https://github.com/kaiserrrrrr/ctrlfplus
 */

import { pipeline, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.0';

const CONFIG = Object.freeze({
  model: 'Kaiserrrrrr/ctrlfplus',
  revision: 'main',
  queryPrefix: 'Represent this sentence for searching relevant passages: ',
  blockSelector: 'p, li, h1, h2, h3, blockquote, td',
  minChars: 35,
  maxBlocks: 600,
  maxCharsPerBlock: 1500,
  embedBatchSize: 16,
  maxHits: 5,
  minScore: 0.5,
  keywordWeight: 0.12,
  debounceMs: 200,
});

env.allowLocalModels = false;
env.useWasmCache = true;

const HOST_ID = 'tfjs-semantic-host';
const PAGE_STYLE_ID = 'tfjs-sf-page-style';
const DEFAULT_STATUS = 'Type a topic, question or phrase.';
const REDUCED_MOTION = matchMedia('(prefers-reduced-motion: reduce)');

const PAGE_CSS = `
.tfjs-sf-hit { background-color: rgba(26, 115, 232, .14) !important; border-radius: 4px !important; }
.tfjs-sf-active { background-color: rgba(26, 115, 232, .30) !important; box-shadow: 0 0 0 2px #1a73e8 !important; }
@media (prefers-color-scheme: dark) {
  .tfjs-sf-hit { background-color: rgba(138, 180, 248, .16) !important; }
  .tfjs-sf-active { background-color: rgba(138, 180, 248, .34) !important; box-shadow: 0 0 0 2px #8ab4f8 !important; }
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

const dot = (a, b) => {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
  return sum;
};
const squash = s => (s || '').replace(/\s+/g, ' ').trim();

function init() {
  const state = {
    extractor: null,
    job: null,
    indexed: false,
    blocks: [],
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

  function collectBlocks() {
    const candidates = [...document.querySelectorAll(CONFIG.blockSelector)]
      .filter(el =>
        !host.contains(el) &&
        !el.closest('script, style, noscript, nav, [aria-hidden="true"]') &&
        el.getClientRects().length > 0 // skip hidden elements
      )
      .map(el => ({ el, text: squash(el.innerText) }))
      .filter(b => b.text.length >= CONFIG.minChars);

    return candidates
      .filter(b => !candidates.some(o => o !== b && b.el.contains(o.el)))
      .slice(0, CONFIG.maxBlocks)
      .map(b => {
        const text = b.text.slice(0, CONFIG.maxCharsPerBlock);
        return { el: b.el, text, lower: text.toLowerCase(), vector: null };
      });
  }

  async function build() {
    try {
      setStatus('Loading model…');
      const extractor = await getExtractor();

      setStatus('Reading the page…');
      state.blocks = collectBlocks();
      const total = state.blocks.length;
      if (total === 0) {
        setStatus('No readable text found on this page.');
        return;
      }

      for (let i = 0; i < total; i += CONFIG.embedBatchSize) {
        const batch = state.blocks.slice(i, i + CONFIG.embedBatchSize);
        const output = await extractor(batch.map(b => b.text), { pooling: 'cls', normalize: true });
        const vectors = output.tolist();
        batch.forEach((b, j) => { b.vector = vectors[j]; });

        const done = Math.min(i + batch.length, total);
        setStatus(`Indexing ${done} of ${total} passages`, done / total);
      }

      state.indexed = true;
      setStatus(`Indexed ${total} passages.`);
    } catch (err) {
      console.error('[Semantic Page Finder]', err);
      setStatus('Could not load the search model. Check your connection and try again.');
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

    console.table(
    state.blocks
    .map(b => ({ score: dot(queryVector, b.vector).toFixed(3), text: b.text.slice(0, 70) }))
    .sort((a, b) => b.score - a.score)
    .slice(0, 8)
    );

    const tokens = query.toLowerCase().split(/\s+/).filter(t => t.length > 1);

    const hits = state.blocks
      .map(block => {
        const semantic = dot(queryVector, block.vector);
        const matched = tokens.filter(t => block.lower.includes(t)).length;
        const keyword = tokens.length ? (matched / tokens.length) * CONFIG.keywordWeight : 0;
        return { block, score: semantic + keyword };
      })
      .filter(h => h.score >= CONFIG.minScore)
      .sort((a, b) => b.score - a.score)
      .slice(0, CONFIG.maxHits);

    showHits(hits);
  }

  function showHits(hits) {
    state.hits = hits;
    if (hits.length === 0) {
      setStatus('No close matches. Try different wording.');
      updateNav();
      return;
    }
    hits.forEach(h => h.block.el.classList.add('tfjs-sf-hit'));
    activate(0);
  }

  function activate(i) {
    state.hits.forEach(h => h.block.el.classList.remove('tfjs-sf-active'));
    state.active = i;

    const { block, score } = state.hits[i];
    block.el.classList.add('tfjs-sf-active');
    block.el.scrollIntoView({
      block: 'center',
      behavior: REDUCED_MOTION.matches ? 'auto' : 'smooth',
    });

    ui.count.textContent = `${i + 1} of ${state.hits.length}`;
    setStatus(`Relevance ${Math.min(100, Math.round(score * 100))}%`);
    updateNav();
  }

  function step(delta) {
    if (state.hits.length === 0) return;
    activate((state.active + delta + state.hits.length) % state.hits.length);
  }

  function clearHits() {
    document
      .querySelectorAll('.tfjs-sf-hit, .tfjs-sf-active')
      .forEach(el => el.classList.remove('tfjs-sf-hit', 'tfjs-sf-active'));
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
