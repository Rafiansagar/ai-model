// The chat app (chat.html): conversation, chat history, model picker. The browser models run in
// recipes/chat.js inside a background worker under the safe-runner watchdog, so a heavy answer is
// stopped and the model unloaded before it can freeze the computer. LM Studio's models run in the
// LM Studio app on this computer, reached through recipes/lmstudio.js.

import { createSafeRunner, Stopped } from '../recipes/safe-runner.js?v=18';
// The same chat.js the worker runs, here only for its tokenizer: counting what fits in the context.
import { MODELS as REPOS, SYSTEM, loadTokenizer, fitMessages, countTokens, countSummaryPrompt, withSummary,
  summaryMessages, tidySummary, titleMessages, cleanTitle, CONTEXT_TOKENS, ANSWER_TOKENS, SUMMARY_TOKENS } from '../recipes/chat.js?v=18';
import { LMS, listModels, chat as lmsChat } from '../recipes/lmstudio.js?v=20';

const V = 18; // bump with the recipe, so browsers fetch the new chat.js (keep the imports above in step)
const MODELS = {
  qwen: { name: 'Qwen2.5 0.5B', note: 'Best answers. Understands many languages.', size: { webgpu: '2 GB', wasm: '512 MB' } },
  smol: { name: 'SmolLM2 360M', note: 'Lightest, for weaker computers. English only.', size: { webgpu: '1.45 GB', wasm: '365 MB' } },
  coder: { name: 'Qwen2.5-Coder 3B', note: 'Best for code. Needs a good GPU; slower answers.', size: { webgpu: '3.2 GB', wasm: null } },
};
const SUGGEST = [
  'Explain what a WordPress plugin is',
  'Give me 3 tips to make a website faster',
  'Write a short product description for a coffee mug',
  'What does HTTPS do, in simple words?',
];
const STORE = 'local-ai-chats';
const PREFS = 'local-ai-chat-model';
const AUTO = 'local-ai-chat-autocompact'; // 'off' turns auto-compact off
const KEEP_RECENT = 2;                     // messages /compact leaves as they are

const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const ICON = {
  copy: '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2"/></svg>',
  check: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12l5 5 9-10"/></svg>',
  again: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M20 11a8 8 0 1 0-2.3 5.7M20 5v6h-6"/></svg>',
  pen: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 20h4L19 9l-4-4L4 16z"/><path d="M14 6l4 4"/></svg>',
  trash: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 7h14M10 7V5h4v2M7 7l1 12h8l1-12"/></svg>',
  file: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/></svg>',
  x: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 7l10 10M17 7L7 17"/></svg>',
  mark: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3l1.9 5.6L19.5 10l-5.6 1.9L12 17.5l-1.9-5.6L4.5 10l5.6-1.4z"/></svg>',
};

// ---------- markdown, small and safe: everything is escaped first ----------
const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const inline = (s) => esc(s)
  .replace(/`([^`\n]+)`/g, '<code>$1</code>')
  .replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>')
  .replace(/(^|[^*\w])\*([^*\n]+)\*(?!\w)/g, '$1<em>$2</em>');
function markdown(src) {
  const lines = src.replace(/\r/g, '').split('\n');
  const out = [];
  let para = [], list = null;
  const flushPara = () => { if (para.length) out.push(`<p>${para.map(inline).join('<br>')}</p>`); para = []; };
  const flushList = () => { if (list) out.push(`<${list.tag}>${list.items.map((i) => `<li>${inline(i)}</li>`).join('')}</${list.tag}>`); list = null; };
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const fence = line.match(/^\s*```\s*([\w+-]*)/);
    if (fence) {
      flushPara(); flushList();
      const code = [];
      while (++i < lines.length && !/^\s*```/.test(lines[i])) code.push(lines[i]);
      out.push(`<div class="code"><div class="code-bar"><span>${esc(fence[1] || 'code')}</span><button type="button" class="code-copy">Copy</button></div><pre><code data-lang="${esc(fence[1].toLowerCase())}">${esc(code.join('\n'))}</code></pre></div>`);
      continue;
    }
    const head = line.match(/^(#{1,4})\s+(.*)/);
    const ul = line.match(/^\s*[-*•]\s+(.*)/);
    const ol = line.match(/^\s*\d+[.)]\s+(.*)/);
    if (!line.trim()) { flushPara(); flushList(); }
    else if (head) { flushPara(); flushList(); out.push(`<h${Math.min(head[1].length + 2, 6)}>${inline(head[2])}</h${Math.min(head[1].length + 2, 6)}>`); }
    else if (ul || ol) {
      flushPara();
      const tag = ul ? 'ul' : 'ol';
      if (list?.tag !== tag) { flushList(); list = { tag, items: [] }; }
      list.items.push((ul || ol)[1]);
    } else if (list && /^\s{2,}\S/.test(line)) list.items[list.items.length - 1] += ` ${line.trim()}`;
    else { flushList(); para.push(line); }
  }
  flushPara(); flushList();
  return out.join('');
}

// ---------- code colours ----------
// highlight.js (the build with the common languages, ~130 KB), loaded the first time code shows up.
// Its output is escaped HTML, so it's as safe as the plain text it replaces.
const HLJS = new URL('../vendor/highlight/11.11.1/highlight.min.js', import.meta.url).href;
const LANG_ALIAS = { html: 'xml', htm: 'xml', svg: 'xml', vue: 'xml', sh: 'bash', shell: 'bash', zsh: 'bash', ps: 'powershell', ps1: 'powershell', py: 'python', js: 'javascript', jsx: 'javascript', ts: 'typescript', tsx: 'typescript', yml: 'yaml', md: 'markdown', 'c++': 'cpp', cs: 'csharp' };
let hljsP = null;
async function colorize(root) {
  const blocks = [...root.querySelectorAll('pre code:not(.hljs)')];
  if (!blocks.length) return;
  let hljs;
  try { hljs = await (hljsP ??= import(HLJS).then((m) => m.default)); } catch { hljsP = null; return; } // offline: stay plain
  for (const code of blocks) {
    if (!code.isConnected || code.classList.contains('hljs')) continue;
    const want = LANG_ALIAS[code.dataset.lang] ?? code.dataset.lang;
    const res = want && hljs.getLanguage(want)
      ? hljs.highlight(code.textContent, { language: want, ignoreIllegals: true })
      : hljs.highlightAuto(code.textContent);
    code.innerHTML = res.value;
    code.classList.add('hljs');
    const tag = code.closest('.code')?.querySelector('.code-bar span');
    if (tag && (!code.dataset.lang || code.dataset.lang === 'code') && res.language) tag.textContent = res.language;
  }
}

// ---------- state ----------
let chats = [];
try { chats = JSON.parse(localStorage.getItem(STORE)) || []; } catch {}
let current = null;           // the open chat: { id, title, messages, updated }
// LM Studio's models join MODELS as 'lms:<id>' once its server answers.
let lmsState = 'unknown'; // 'unknown' | 'ok' | 'off' (server not reachable)
const isLms = (k) => !!MODELS[k]?.lms;
const lmsName = (id) => id.replace(/^[^/]+\//, '').replace(/-(instruct|chat|it)$/i, '').replace(/^./, (c) => c.toUpperCase());
function addLms({ id, context, quant, loaded, vision }) {
  MODELS[`lms:${id}`] = { lms: id, name: lmsName(id), context, quant, loaded, vision };
}
// Can the chosen model see images? Only LM Studio's vision models can, here.
const sees = () => !!MODELS[model]?.vision;
if (localStorage.getItem(PREFS)?.startsWith('lms:')) addLms({ id: localStorage.getItem(PREFS).slice(4), context: 4096 });
let model = MODELS[localStorage.getItem(PREFS)] ? localStorage.getItem(PREFS) : 'qwen';
// How many tokens the chosen model sees at once.
const ctx = () => MODELS[model]?.context ?? CONTEXT_TOKENS;
let loaded = null;            // { model, device } in the worker
let warming = null;           // a background load started when the page opened: { model, promise }
let answering = false;        // an answer is being written (the Stop button is showing)
let cancelled = false;        // Stop was pressed while the answer waited for the model
let live = null;              // the answer being written: { text, body, raf }
const progress = {};

// Keep the newest chats that fit in localStorage (attached files make chats big).
const save = () => {
  for (let n = 50; n > 0; n -= 5) {
    try { localStorage.setItem(STORE, JSON.stringify(chats.slice(0, n))); return; } catch {}
  }
};

// ---------- the model runner ----------
const runner = createSafeRunner(`recipes/chat.js?v=${V}` /* relative to the page */, {
  timeLimitMs: Infinity, // no time limit: used locally, and Stop ends a long answer
  onProgress: onBeat,
});

// Progress from the model: download progress, and the answer or summary as it's written.
function onBeat(e) {
  if (e?.status === 'summary') { live?.onSummary?.(e.text ?? ''); return; }
  if (e?.status === 'token') {
    if (!live) return;
    live.text += e.text ?? '';
    live.raf ??= requestAnimationFrame(() => { live && (live.raf = null, paint(live)); });
    return;
  }
  if (e?.status !== 'progress' || !e.file || !live) return;
  progress[e.file] = e.progress;
  const vals = Object.values(progress);
  const pct = Math.round(vals.reduce((a, b) => a + b, 0) / vals.length);
  // Transformers.js reports progress for files read from the browser's cache too, so say which.
  const name = MODELS[model].name;
  const weights = Object.keys(progress).some((f) => f.endsWith('.onnx')); // the big file, not just the small ones
  live.loading.textContent = pct >= 100 && weights
    ? `Starting ${name}…`
    : live.cached ? `Loading ${name} from this browser — ${pct}%` : `Downloading ${name} (first time only) — ${pct}%`;
  live.bar.style.width = `${pct}%`;
}

// ---------- LM Studio ----------
let lmsAbort = null; // stops the answer LM Studio is writing

// Ask LM Studio for its models and put them in the picker.
async function refreshLms() {
  try {
    const list = await listModels();
    for (const k of Object.keys(MODELS)) if (isLms(k) && k !== model) delete MODELS[k];
    for (const m of list) addLms(m);
    lmsState = 'ok';
  } catch { lmsState = 'off'; }
  renderPicker();
  updateMeter();
}

// One streamed request to LM Studio, its pieces shown as they arrive.
async function viaLms(messages, { maxTokens, status = 'token' } = {}) {
  lmsAbort = new AbortController();
  let lmsStarted = false; // the server answered, so a later network error means it dropped the answer
  try {
    return (await lmsChat(MODELS[model].lms, messages, { signal: lmsAbort.signal, maxTokens, onStart: () => { lmsStarted = true; }, onToken: (text) => onBeat({ status, text }) })).trim();
  } catch (err) {
    if (err.name === 'AbortError') throw new Stopped('user', 'Stopped.');
    // "terminated" / "network error": LM Studio dropped the answer, usually because a request for another
    // model made it unload this one (it keeps one automatically loaded model at a time).
    if (err instanceof TypeError && lmsStarted) throw new Error(`LM Studio stopped this answer partway. Usually another chat or PC asked for a different model, and LM Studio unloaded this one to load it. Send again, or in LM Studio turn off Server Settings › "Only Keep Last JIT Loaded Model".`);
    if (err instanceof TypeError) throw new Error(`Couldn't reach LM Studio at ${LMS}. Start its server (Developer tab) and turn on CORS in its settings.`);
    throw err;
  } finally { lmsAbort = null; }
}

// Write the answer: in the worker for a browser model, in LM Studio for one of its models.
async function reply(messages, system) {
  if (!isLms(model)) return runner.call('reply', messages, { model, system });
  const fit = fitMessages(await tokenizer(), messages, { system, contextTokens: ctx() });
  if (!fit.fits) throw new Error(`The message is too long: ${fit.tokens} tokens, and at most ${fit.budget} fit.`);
  // fitMessages keeps only role and text, so the kept messages get their images back here.
  const from = messages.length - fit.messages.length;
  const kept = fit.messages.map((m, i) => {
    const images = sees() ? messages[from + i].images : null;
    if (!images?.length) return m;
    return { role: m.role, content: [{ type: 'text', text: m.content }, ...images.map((url) => ({ type: 'image_url', image_url: { url } }))] };
  });
  return viaLms([{ role: 'system', content: system }, ...kept]);
}

async function summarize(transcript, previous, tok) {
  if (!isLms(model)) return runner.call('summarize', transcript, { model, previous });
  return tidySummary(await viaLms(summaryMessages(transcript, previous), { maxTokens: SUMMARY_TOKENS, status: 'summary' }), tok);
}

// ---------- chat titles ----------
// A chat starts named after its first message; after the first real exchange the model names it.
// Greetings ("hi", "hello there") say nothing about the chat, so naming waits for the next message.
const GREETING = /^(hi+|hey+|hello+|hiya|yo|sup|good (morning|afternoon|evening)|how are you|what'?s up|thanks?( you)?|ok(ay)?)\b[\s!.?,]*(there|again)?[\s!.?]*$/i;
const firstTitle = (text) => (text.length > 48 ? `${text.slice(0, 46)}…` : text);

async function nameChat(chat) {
  if (chat.named || chat.titled) return;
  const msgs = chat.messages, a = msgs.at(-1), q = msgs.at(-2);
  if (a?.role !== 'assistant' || q?.role !== 'user') return;
  const question = forModel(q).content.trim();
  if (!q.files?.length && (GREETING.test(question) || question.length < 6)) return;
  setStatus('busy', 'Naming the chat…');
  let t = '';
  if (isLms(model)) t = cleanTitle(await viaLms(titleMessages(question, a.content), { maxTokens: 16, status: 'title' }));
  else t = await runner.call('title', question, a.content, { model });
  chat.titled = true; // one try per chat, so a weak model doesn't keep renaming it
  if (!t || chat.named) return;
  chat.title = t;
  save();
  renderHistory();
}

function setStatus(state, text) {
  $('status').dataset.state = state;
  $('statusText').textContent = text;
}

// Is this model's weights file already saved in the browser (Cache Storage, or IndexedDB on plain http)?
async function isSaved(key) {
  if (isLms(key)) return true;
  try {
    const store = 'caches' in self && self.isSecureContext ? await caches.open('transformers-cache') : null;
    if (!store) return false;
    return (await store.keys()).some((r) => r.url.includes(`/${REPOS[key]}/`) && r.url.includes('/onnx/'));
  } catch { return false; }
}

// ---------- picker ----------
function renderPicker() {
  $('pickerName').textContent = MODELS[model].name;
  const menu = $('pickerMenu');
  menu.replaceChildren();
  const entries = Object.entries(MODELS);
  const inBrowser = entries.filter(([k]) => !isLms(k)), inLms = entries.filter(([k]) => isLms(k));
  menu.append(el('div', 'pick-head', 'In this browser'));
  for (const e of inBrowser) menu.append(pickItem(...e));
  menu.append(el('div', 'pick-head', 'On this PC · LM Studio'));
  if (lmsState === 'off') menu.append(el('p', 'pick-note', `LM Studio isn't reachable. Start its server (Developer tab) with CORS turned on, then open this menu again.`));
  else if (lmsState === 'unknown') menu.append(el('p', 'pick-note', 'Looking for LM Studio…'));
  else if (!inLms.length) menu.append(el('p', 'pick-note', 'LM Studio has no chat models downloaded yet.'));
  for (const e of inLms) menu.append(pickItem(...e));
}

function pickItem(key, m) {
  const b = el('button', 'pick');
  b.type = 'button';
  b.setAttribute('role', 'menuitemradio');
  b.setAttribute('aria-checked', String(key === model));
  const txt = el('span', 'pick-text');
  if (m.lms) txt.append(el('strong', null, m.name), el('small', null, `${m.vision ? 'Sees images · ' : ''}${m.quant ? `${m.quant} · ` : ''}${m.context.toLocaleString()} tokens · ${m.loaded ? 'loaded' : 'loads on first message'}`));
  else txt.append(el('strong', null, m.name), el('span', null, m.note), el('small', null, `Download once: ${m.size.webgpu} (GPU) · ${m.size.wasm ? `${m.size.wasm} (CPU)` : 'GPU only'}`));
  const tick = el('span', 'pick-tick');
  tick.innerHTML = ICON.check;
  b.append(txt, tick);
  b.onclick = () => {
    model = key;
    localStorage.setItem(PREFS, key);
    closePicker();
    renderPicker();
    if (loaded && loaded.model !== key) setStatus('idle', 'Loads on next message');
    maybeWarm();
    updateMeter();
    $('input').focus();
  };
  return b;
}
function closePicker() { $('pickerMenu').hidden = true; $('pickerBtn').setAttribute('aria-expanded', 'false'); }
$('pickerBtn').onclick = (e) => {
  e.stopPropagation();
  if (answering) return;
  const open = $('pickerMenu').hidden;
  $('pickerMenu').hidden = !open;
  $('pickerBtn').setAttribute('aria-expanded', String(open));
  if (open) refreshLms();
};
document.addEventListener('click', (e) => { if (!e.target.closest('.picker')) closePicker(); });
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') { closePicker(); closeSide(); } });

// ---------- sidebar ----------
const mobile = () => matchMedia('(max-width: 820px)').matches;
function openSide() { $('app').classList.add('side-shown'); $('app').classList.remove('side-hidden'); if (mobile()) $('scrim').hidden = false; }
function closeSide() { if (mobile()) $('app').classList.remove('side-shown'); else $('app').classList.add('side-hidden'); $('scrim').hidden = true; }
$('sideOpen').onclick = openSide;
$('sideClose').onclick = closeSide;
$('scrim').onclick = closeSide;

function renderHistory() {
  const list = $('history');
  list.replaceChildren();
  for (const c of chats) {
    const li = el('li', c === current ? 'on' : '');
    const open = el('button', 'h-open', c.title);
    open.type = 'button';
    open.title = c.title;
    open.onclick = () => { stopAnswer(); openChat(c); if (mobile()) closeSide(); };
    const ren = el('button', 'h-ren');
    ren.type = 'button';
    ren.setAttribute('aria-label', `Rename "${c.title}"`);
    ren.innerHTML = ICON.pen;
    ren.onclick = () => renameChat(c, li);
    open.ondblclick = () => renameChat(c, li);
    const del = el('button', 'h-del');
    del.type = 'button';
    del.setAttribute('aria-label', `Delete "${c.title}"`);
    del.innerHTML = ICON.trash;
    del.onclick = () => {
      if (!confirm(`Delete "${c.title}"?`)) return;
      chats = chats.filter((x) => x !== c);
      save();
      if (c === current) newChat(); else renderHistory();
    };
    li.append(open, ren, del);
    list.append(li);
  }
  if (!chats.length) list.append(el('li', 'h-empty', 'No chats yet.'));
}

// Rename a chat in place: Enter or leaving the box saves, Escape cancels.
function renameChat(c, li) {
  const box = el('input', 'h-input');
  box.value = c.title;
  box.maxLength = 80;
  box.setAttribute('aria-label', 'Chat name');
  li.replaceChildren(box);
  li.classList.add('editing');
  box.focus();
  box.select();
  let done = false;
  const finish = (keep) => {
    if (done) return;
    done = true;
    const t = box.value.trim().replace(/\s+/g, ' ');
    if (keep && t && t !== c.title) { c.title = t; c.named = true; save(); }
    renderHistory();
  };
  box.onkeydown = (e) => {
    if (e.key === 'Enter') { e.preventDefault(); finish(true); }
    if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); finish(false); }
  };
  box.onblur = () => finish(true);
}

// ---------- the thread ----------
const scroller = $('scroll');
const nearBottom = () => scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 80;
let stick = true;
scroller.addEventListener('scroll', () => { stick = nearBottom(); $('toBottom').hidden = stick; });
const toBottom = (force) => { if (force || stick) scroller.scrollTop = scroller.scrollHeight; };
$('toBottom').onclick = () => { stick = true; scroller.scrollTo({ top: scroller.scrollHeight, behavior: 'smooth' }); };

function setEmpty() {
  const empty = !current?.messages.length;
  $('main').classList.toggle('empty', empty);
  $('welcome').hidden = !empty;
  $('chips').hidden = !empty;
}

function userTurn(text, files = []) {
  const li = el('li', 'turn user');
  if (files.length) {
    const row = el('ul', 'sent-files');
    for (const f of files) row.append(fileChip(f));
    li.append(row);
  }
  if (text) li.append(el('div', 'bubble', text));
  $('thread').append(li);
  return li;
}

function assistantTurn(text, { time, last } = {}) {
  const li = el('li', 'turn bot');
  const mark = el('span', 'avatar');
  mark.innerHTML = ICON.mark;
  const col = el('div', 'bot-col');
  const body = el('div', 'md');
  if (text != null) body.innerHTML = markdown(text);
  const tools = el('div', 'tools');
  col.append(body, tools);
  li.append(mark, col);
  $('thread').append(li);
  if (text != null) addTools({ li, body, tools, text, time, last });
  return { li, body, tools, col };
}

function addTools({ tools, text, time }) {
  tools.replaceChildren();
  const copy = el('button', 'tool');
  copy.type = 'button';
  copy.setAttribute('aria-label', 'Copy the answer');
  copy.innerHTML = ICON.copy;
  copy.onclick = async () => {
    await copyText(text);
    copy.innerHTML = ICON.check;
    setTimeout(() => { copy.innerHTML = ICON.copy; }, 1400);
  };
  const again = el('button', 'tool again');
  again.type = 'button';
  again.setAttribute('aria-label', 'Write the answer again');
  again.innerHTML = ICON.again;
  again.onclick = regenerate;
  tools.append(copy, again);
  if (time) tools.append(el('span', 'time', time));
}

function noteTurn(text, cls = '') {
  const li = el('li', `turn note ${cls}`);
  li.append(el('div', 'note-box', text));
  $('thread').append(li);
  toBottom(true);
  return li;
}

function paint(l) {
  l.body.innerHTML = markdown(l.text) || '';
  l.body.classList.toggle('writing', true);
  l.wait.hidden = !!l.text;
  toBottom();
}

function renderThread() {
  $('thread').replaceChildren();
  const msgs = current?.messages ?? [];
  const upto = summaryOf(current)?.upto ?? 0;
  msgs.forEach((m, i) => {
    const t = m.role === 'user' ? userTurn(m.content, m.files) : assistantTurn(m.content, { time: m.time }).li;
    t.dataset.i = i;
    t.classList.toggle('summarised', i < upto);
  });
  renderSummaryCard();
  colorize($('thread'));
  markLast();
  setEmpty();
  stick = true;
  toBottom(true);
}
// Only the last answer can be written again.
function markLast() {
  const bots = $('thread').querySelectorAll('.turn.bot');
  bots.forEach((b, i) => b.classList.toggle('last', i === bots.length - 1));
}

// ---------- chats ----------
// Each chat has its own address, chat.html#<id>: reload reopens it, Back goes to the one before.
function setUrl(id, push = true) {
  const url = id ? `#${id}` : location.pathname + location.search;
  if ((location.hash.slice(1) || null) === (id || null)) return;
  history[push ? 'pushState' : 'replaceState'](null, '', url);
}
const chatFromUrl = () => chats.find((c) => c.id === decodeURIComponent(location.hash.slice(1))) ?? null;
addEventListener('popstate', () => {
  stopAnswer();
  const c = chatFromUrl();
  if (c) openChat(c, { url: false }); else newChat({ url: false });
});

function newChat({ url = true } = {}) {
  current = null;
  if (url) setUrl(null);
  renderThread();
  renderHistory();
  updateMeter();
  $('input').focus();
}
function openChat(c, { url = true } = {}) {
  current = c;
  if (url) setUrl(c.id);
  renderThread();
  renderHistory();
  updateMeter();
}

// ---------- background start ----------
// A reload empties memory, so the model has to be started again: read from the browser's storage
// and set up on the GPU or CPU (about 4 s on a GPU, 45 s on a CPU). When the chosen model is
// already saved, start that as soon as the page opens, so it's usually ready by the first message.
// Never for a model that isn't saved: a first download only happens when someone sends.
const where = (d) => (d === 'lms' ? 'LM Studio' : d === 'webgpu' ? 'GPU' : 'CPU');
const label = (l) => `${MODELS[l.model]?.name ?? l.model} · ${where(l.device)}`;

function warm(key) {
  if (loaded?.model === key || warming || answering) return;
  const promise = runner.call('load', { model: key }).then((r) => {
    loaded = r;
    return r;
  });
  warming = { model: key, promise };
  setStatus('busy', `Starting ${MODELS[key].name}…`);
  promise
    .then((r) => { if (!answering) setStatus('ready', label(r)); })
    .catch((err) => { console.warn('Background start stopped:', err.message); if (!answering) setStatus('idle', 'Not loaded'); })
    .finally(() => { warming = null; });
}

async function maybeWarm() {
  if (isLms(model)) return;
  if (location.protocol === 'file:' || loaded?.model === model || warming || answering) return;
  if (await isSaved(model)) warm(model);
}

// Stop the answer being written. A background start on its own is left to finish.
function stopAnswer() {
  if (!answering) return;
  cancelled = true;
  if (lmsAbort) lmsAbort.abort(); else runner.stop();
}

// ---------- sending ----------
// The "working" line: dots, a label, and a progress rail for loads.
function waitBox() {
  const wait = el('div', 'wait');
  const loading = el('span', 'wait-text', '');
  const bar = el('i');
  const rail = el('span', 'rail');
  rail.append(bar);
  rail.hidden = true;
  wait.append(el('span', 'dots'), loading, rail);
  return { wait, loading, bar, rail };
}

// Make sure the chosen model is in the worker: wait for a background start, or load it.
async function ensureModel(l) {
  if (isLms(model)) { loaded = { model, device: 'lms' }; return; } // LM Studio loads it on the first request
  if (warming) { // the page started loading a model when it opened: let that finish first
    l.cached = true; // only saved models are started in the background
    l.loading.textContent = `Starting ${MODELS[warming.model].name}…`;
    setStatus('busy', 'Starting…');
    await warming.promise.catch(() => {});
    if (cancelled) throw new Stopped('user', 'Stopped.');
  }
  if (loaded?.model !== model) {
    for (const k in progress) delete progress[k];
    l.cached = await isSaved(model);
    l.loading.textContent = `Loading ${MODELS[model].name}${l.cached ? ' from this browser' : ''}…`;
    l.rail.hidden = false;
    setStatus('busy', 'Loading…');
    loaded = await runner.call('load', { model });
    l.rail.hidden = true;
  }
}

async function answer() {
  const ui = assistantTurn(null);
  ui.li.dataset.i = current.messages.length;
  const { wait, loading, bar, rail } = waitBox();
  ui.col.prepend(wait);
  live = { text: '', body: ui.body, wait, loading, bar, rail, raf: null };
  toBottom(true);
  busy(true);
  cancelled = false;
  const chat = current;
  try {
    await ensureModel(live);
    // Auto-compact: when the chat no longer fits, summarise its older part instead of forgetting it.
    if (autoCompact()) {
      const tok = await tokenizer();
      const fit = fitMessages(tok, liveMessages(chat).map(forModel), { system: systemFor(chat), contextTokens: ctx() });
      const end = chat.messages.length - (KEEP_RECENT + 1); // the last exchange and the new question stay
      if (fit.dropped && end - (summaryOf(chat)?.upto ?? 0) >= 2) {
        loading.textContent = 'Memory is full: summarising earlier messages…';
        setStatus('busy', 'Compacting…');
        await compact(chat, { end, l: live, tok });
        if (chat === current) { renderThread(); ui.li.dataset.i = chat.messages.length; $('thread').append(ui.li); toBottom(true); }
      }
    }
    loading.textContent = '';
    setStatus('busy', `Writing · ${where(loaded.device)}`);
    const t0 = performance.now();
    const text = await reply(liveMessages(chat).map(forModel), systemFor(chat));
    const time = `${((performance.now() - t0) / 1000).toFixed(1)} s`;
    chat.messages.push({ role: 'assistant', content: text || '(No answer.)', time });
    if (chat === current) {
      ui.body.innerHTML = markdown(text || '(No answer.)');
      colorize(ui.body);
      addTools({ tools: ui.tools, text, time });
    }
    try { await nameChat(chat); } catch (err) {
      console.warn('Naming the chat stopped:', err.message);
      if (err instanceof Stopped && !isLms(model)) loaded = null;
    }
  } catch (err) {
    console.error(err);
    const partial = live?.text.trim();
    if (partial) {
      chat.messages.push({ role: 'assistant', content: partial });
      addTools({ tools: ui.tools, text: partial });
      colorize(ui.body);
    } else ui.li.remove();
    if (err instanceof Stopped && !isLms(model)) loaded = null;
    if (!(err instanceof Stopped && err.reason === 'user')) {
      noteTurn(err instanceof Stopped
        ? `${err.message} The model was unloaded to protect the computer. Try a shorter question, or switch to SmolLM2 360M.`
        : `Something went wrong: ${err.message}`, 'err');
    }
  } finally {
    if (live?.raf) cancelAnimationFrame(live.raf);
    live = null;
    wait.remove();
    ui.body.classList.remove('writing');
    chat.updated = Date.now();
    save();
    markLast();
    busy(false);
    updateMeter();
    setStatus(loaded ? 'ready' : 'idle', loaded ? label(loaded) : 'Not loaded');
    toBottom();
  }
}

// Returns false when the message wasn't sent (too long, or busy), so the composer keeps it.
async function send(text, files = []) {
  text = text.trim();
  if ((!text && !files.length) || answering || reading) return false;
  if (isLms(model) && !sees() && files.some((f) => f.image)) await refreshLms();
  if (files.some((f) => f.image) && !sees()) {
    noteTurn(`${MODELS[model].name} can't see images. Pick a model marked "Sees images" (LM Studio vision models), or remove the image.`, 'err');
    return false;
  }
  const msg = { role: 'user', content: text };
  if (files.length) msg.files = files.map(({ name, size, text: t, tokens, cut, pages, image }) => ({ name, size, text: t, tokens, cut, pages, image }));
  const tok = await tokenizer().catch(() => null);
  if (tok) {
    const one = fitMessages(tok, [forModel(msg)], { contextTokens: ctx() });
    if (!one.fits) {
      noteTurn(`That message is too long for the model's memory: ${one.tokens.toLocaleString()} tokens, and at most ${one.budget.toLocaleString()} fit. Shorten it or remove a file.`, 'err');
      return false;
    }
  }
  const title = text || files.map((f) => f.name).join(', ');
  if (!current) {
    current = { id: Date.now().toString(36), title: firstTitle(title), messages: [], updated: Date.now() };
    chats.unshift(current);
    setUrl(current.id, false); // the new chat takes over this address, so Back doesn't land on an empty chat
  } else if (chats[0] !== current) { chats = [current, ...chats.filter((c) => c !== current)]; }
  current.messages.push(msg);
  save();
  setEmpty();
  renderHistory();
  userTurn(text, msg.files).dataset.i = current.messages.length - 1;
  stick = true;
  await answer();
  return true;
}

async function regenerate() {
  if (answering || !current) return;
  const msgs = current.messages;
  if (msgs.at(-1)?.role !== 'assistant') return;
  msgs.pop();
  const bots = $('thread').querySelectorAll('.turn.bot');
  bots[bots.length - 1]?.remove();
  $('thread').querySelectorAll('.turn.note').forEach((n) => n.remove());
  await answer();
}

function busy(on) {
  answering = on;
  $('composer').classList.toggle('busy', on);
  $('send').setAttribute('aria-label', on ? 'Stop' : 'Send');
  $('send').disabled = !on && !canSend();
  $('pickerBtn').disabled = on;
}

// ---------- composer ----------
const input = $('input');
const grow = () => { input.style.height = 'auto'; input.style.height = `${Math.min(input.scrollHeight, 220)}px`; };
input.addEventListener('input', () => { grow(); if (!answering) $('send').disabled = !canSend(); meterSoon(); showSlash(); });
input.addEventListener('keydown', (e) => {
  if (slashKeys(e)) return;
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); $('composer').requestSubmit(); }
});
$('composer').onsubmit = async (e) => {
  e.preventDefault();
  if (answering) { stopAnswer(); return; }
  if (!canSend()) return;
  if (runCommand(input.value.trim())) return;
  const text = input.value, files = pending;
  input.value = '';
  pending = [];
  renderAttached();
  grow();
  $('send').disabled = true;
  if (!(await send(text, files))) { // give it back to fix
    input.value = text;
    pending = files;
    renderAttached();
    grow();
    $('send').disabled = !canSend();
  }
};
$('newChat').onclick = () => { stopAnswer(); newChat(); if (mobile()) closeSide(); };

for (const s of SUGGEST) {
  const b = el('button', 'chip', s);
  b.type = 'button';
  b.onclick = () => send(s);
  $('chips').append(b);
}

// copy buttons inside code blocks
$('thread').addEventListener('click', async (e) => {
  const b = e.target.closest('.code-copy');
  if (!b) return;
  await copyText(b.closest('.code').querySelector('code').textContent);
  b.textContent = 'Copied';
  setTimeout(() => { b.textContent = 'Copy'; }, 1400);
});

function copyText(text) {
  if (navigator.clipboard && self.isSecureContext) return navigator.clipboard.writeText(text);
  const ta = el('textarea');
  ta.value = text;
  ta.style.cssText = 'position:fixed;opacity:0';
  document.body.append(ta);
  ta.select();
  document.execCommand('copy');
  ta.remove();
  return Promise.resolve();
}

// ---------- compacting ----------
// /compact (or auto-compact when the chat fills up) has the model rewrite the older messages as a
// short summary. The messages stay on screen and saved; the model is sent the summary instead of
// them, plus the recent messages in full. The summary shows as a card in the chat, and can be edited.
const autoCompact = () => localStorage.getItem(AUTO) !== 'off';
const summaryOf = (c) => (c?.summary && c.summary.upto <= c.messages.length ? c.summary : null);
const systemFor = (c) => withSummary(SYSTEM, summaryOf(c)?.text);
const liveMessages = (c) => (c?.messages ?? []).slice(summaryOf(c)?.upto ?? 0);

// One message as transcript text for the summary.
function lineOf(m) {
  const files = (m.files ?? []).map((f) => (f.image ? `[shared image ${f.name}]\n` : `[shared file ${f.name}${f.cut ? ', first part only' : ''}]\n${f.text}\n[end of ${f.name}]\n`)).join('');
  return `${m.role === 'user' ? 'User' : 'Assistant'}: ${files}${m.content}`;
}

// Summarise chat.messages[upto, end) into chat.summary, a part at a time when it's long.
async function compact(chat, { end, l, tok }) {
  tok ??= await tokenizer();
  const start = summaryOf(chat)?.upto ?? 0;
  let previous = summaryOf(chat)?.text ?? '';
  let i = start;
  while (i < end) {
    const room = ctx() - SUMMARY_TOKENS - countSummaryPrompt(tok, '', previous) - 40;
    if (room < 150) throw new Error('The summary so far is too long to add to. Edit it shorter, or start a new chat.');
    const lines = [];
    let used = 0;
    while (i < end) {
      let line = lineOf(chat.messages[i]);
      let n = tok.encode(line).length + 2;
      if (n > room && !lines.length) { line = `${cutToFit(tok, line, room - 12).text} […]`; n = room; }
      if (used + n > room) break;
      lines.push(line);
      used += n;
      i++;
    }
    const part = `Summarising messages ${start + 1}–${i} of ${chat.messages.length}`;
    let words = 0;
    l.loading.textContent = `${part}…`;
    l.onSummary = (t) => { words += t.split(/\s+/).filter(Boolean).length; l.loading.textContent = `${part}: ${words} words written`; };
    previous = await summarize(lines.join('\n\n'), previous, tok);
    if (cancelled) throw new Stopped('user', 'Stopped.');
  }
  l.onSummary = null;
  chat.summary = { text: previous, upto: end, tokens: tok.encode(previous).length, at: Date.now() };
  chat.updated = Date.now();
  save();
}

// /compact: summarise everything but the last exchange.
async function runCompact() {
  if (answering) return;
  const chat = current;
  const start = summaryOf(chat)?.upto ?? 0, end = (chat?.messages.length ?? 0) - KEEP_RECENT;
  if (!chat || end - start < 2) {
    noteTurn(start ? 'Nothing new to compact: the summary already covers everything but the last exchange.' : 'Nothing to compact yet: the chat is still short.');
    return;
  }
  const li = el('li', 'turn note working');
  const box = waitBox();
  li.append(box.wait);
  $('thread').append(li);
  toBottom(true);
  live = { text: '', body: el('div'), ...box, raf: null };
  busy(true);
  cancelled = false;
  let error = null, done = false;
  try {
    await ensureModel(live);
    setStatus('busy', 'Compacting…');
    await compact(chat, { end, l: live });
    done = true;
  } catch (err) {
    console.error(err);
    if (err instanceof Stopped && !isLms(model)) loaded = null;
    if (!(err instanceof Stopped && err.reason === 'user')) error = `Couldn't compact: ${err.message}`;
  } finally {
    live = null;
    li.remove();
    busy(false);
    if (chat === current) {
      renderThread();
      if (done) compactedNote(chat);
      if (error) noteTurn(error, 'err');
    }
    updateMeter();
    setStatus(loaded ? 'ready' : 'idle', loaded ? label(loaded) : 'Not loaded');
  }
}

// A note where /compact was run, since the summary card itself sits higher up, where the summary ends.
function compactedNote(chat) {
  const n = chat.summary.upto;
  const li = noteTurn(`Compacted: ${n} earlier message${n === 1 ? ' is' : 's are'} now a summary of ${chat.summary.tokens.toLocaleString()} tokens. Your last question and answer are kept in full.`, 'done');
  const go = el('button', 'note-link', 'View summary ↑');
  go.type = 'button';
  go.onclick = () => $('thread').querySelector('.summary-card')?.scrollIntoView({ behavior: 'smooth', block: 'center' });
  li.querySelector('.note-box').append(' ', go);
}

function renderSummaryCard() {
  $('thread').querySelector('.summary-card')?.remove();
  const s = summaryOf(current);
  if (!s) return;
  const li = el('li', 'turn summary-card');
  const head = el('div', 'sum-head');
  const toggle = el('button', 'sum-toggle');
  toggle.type = 'button';
  toggle.setAttribute('aria-expanded', 'false');
  toggle.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M9 6l6 6-6 6"/></svg>';
  toggle.append(el('strong', null, 'Earlier messages summarised'),
    el('span', null, `${s.upto} message${s.upto === 1 ? '' : 's'} · ${s.tokens.toLocaleString()} tokens${s.edited ? ' · edited' : ''}`));
  const edit = el('button', 'sum-edit', 'Edit');
  edit.type = 'button';
  head.append(toggle, edit);
  const body = el('div', 'sum-body md');
  body.innerHTML = markdown(s.text);
  colorize(body);
  body.hidden = true;
  li.append(head, body);
  toggle.onclick = () => {
    body.hidden = !body.hidden;
    toggle.setAttribute('aria-expanded', String(!body.hidden));
  };
  edit.onclick = () => {
    if (answering) return;
    const ta = el('textarea', 'sum-input');
    ta.value = s.text;
    ta.rows = Math.min(14, s.text.split('\n').length + 2);
    const saveBtn = el('button', 'sum-save', 'Save');
    const cancel = el('button', 'sum-cancel', 'Cancel');
    saveBtn.type = cancel.type = 'button';
    const form = el('div', 'sum-form');
    const buttons = el('div', 'sum-buttons');
    buttons.append(saveBtn, cancel);
    form.append(el('p', null, 'The model sees this instead of the messages above. Fix anything it got wrong, or add what it should remember.'), ta, buttons);
    body.replaceWith(form);
    edit.hidden = true;
    ta.focus();
    cancel.onclick = renderSummaryCard;
    saveBtn.onclick = async () => {
      const text = ta.value.trim();
      if (!text) { delete current.summary; }
      else {
        s.text = text;
        s.edited = true;
        try { s.tokens = (await tokenizer()).encode(text).length; } catch {}
      }
      save();
      renderThread();
      updateMeter();
    };
  };
  const at = $('thread').querySelector(`.turn[data-i="${s.upto}"]`);
  if (at) at.before(li); else $('thread').append(li);
}

// ---------- slash commands ----------
const COMMANDS = [
  { name: '/compact', hint: "Summarise older messages to free up the model's memory", run: runCompact },
  { name: '/new', hint: 'Start a new chat', run: () => newChat() },
];
let slashIndex = 0;

function slashMatches() {
  const v = input.value;
  if (!/^\/\w*$/.test(v) || pending.length) return [];
  return COMMANDS.filter((c) => c.name.startsWith(v.toLowerCase()));
}

function showSlash() {
  const list = $('slash');
  const found = slashMatches();
  list.hidden = !found.length;
  if (!found.length) return;
  slashIndex = Math.min(slashIndex, found.length - 1);
  list.replaceChildren(...found.map((c, i) => {
    const li = el('li', i === slashIndex ? 'on' : '');
    li.setAttribute('role', 'option');
    li.setAttribute('aria-selected', String(i === slashIndex));
    li.append(el('strong', null, c.name), el('span', null, c.hint));
    li.onmousedown = (e) => { e.preventDefault(); pick(c); };
    return li;
  }));
}

function pick(c) {
  input.value = '';
  grow();
  $('slash').hidden = true;
  $('send').disabled = !canSend();
  updateMeter();
  c.run();
}

// Enter / Tab / arrows while the command list is open. Returns true when it handled the key.
function slashKeys(e) {
  const found = $('slash').hidden ? [] : slashMatches();
  if (!found.length) return false;
  if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
    e.preventDefault();
    slashIndex = (slashIndex + (e.key === 'ArrowDown' ? 1 : found.length - 1)) % found.length;
    showSlash();
    return true;
  }
  if (e.key === 'Tab') { e.preventDefault(); input.value = found[slashIndex].name; showSlash(); return true; }
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); pick(found[slashIndex]); return true; }
  if (e.key === 'Escape') { $('slash').hidden = true; return true; }
  return false;
}

// A typed command, sent with Enter or the send button.
function runCommand(text) {
  const c = COMMANDS.find((x) => x.name === text.toLowerCase());
  if (!c || pending.length) return false;
  pick(c);
  return true;
}
input.addEventListener('blur', () => { setTimeout(() => { $('slash').hidden = true; }, 100); });

// ---------- files ----------
// What the model is sent for a message: its files' text first, then what was typed.
// Images go along as .images (data URLs) and only a model that sees images is sent them.
function forModel(m) {
  if (!m.files?.length) return { role: m.role, content: m.content };
  const docs = m.files.filter((f) => !f.image), pics = m.files.filter((f) => f.image);
  const files = docs.map((f) => `File: ${f.name}${f.cut ? ' (only the first part of it)' : ''}\n-----\n${f.text}\n----- end of ${f.name} -----`).join('\n\n');
  const note = pics.map((f) => `[Image: ${f.name}]`).join(' ');
  const ask = m.content || (pics.length && !docs.length ? 'Describe this image.' : 'Summarise this file.');
  const out = { role: m.role, content: [files, note, ask].filter(Boolean).join('\n\n') };
  if (pics.length) out.images = pics.map((f) => f.image);
  return out;
}

// An image, made at most IMAGE_SIDE px on its longer side and saved as JPEG, so chats stay small enough to keep.
const IMAGE_SIDE = 1024;
const IMAGE_TOKENS = 512; // rough room an image takes in a vision model's memory
async function readImage(file) {
  if (file.size > 20 * 1048576) throw new Error(`${file.name} is over 20 MB.`);
  const bmp = await createImageBitmap(file).catch(() => { throw new Error(`${file.name}: this image type can't be read.`); });
  const k = Math.min(1, IMAGE_SIDE / Math.max(bmp.width, bmp.height));
  const c = document.createElement('canvas');
  c.width = Math.round(bmp.width * k);
  c.height = Math.round(bmp.height * k);
  const g = c.getContext('2d');
  g.fillStyle = '#fff';
  g.fillRect(0, 0, c.width, c.height);
  g.drawImage(bmp, 0, 0, c.width, c.height);
  bmp.close();
  return { image: c.toDataURL('image/jpeg', 0.85), w: c.width, h: c.height };
}

const TEXT_EXT = /\.(txt|md|markdown|csv|tsv|json|xml|html?|css|m?js|tsx?|jsx|php|py|java|c|cpp|h|cs|go|rb|rs|sh|bat|ps1|sql|ya?ml|ini|toml|log|srt|vtt)$/i;
const PDFJS = new URL('../vendor/pdfjs/4.10.38', import.meta.url).href;
const FILE_ROOM = 150; // tokens kept free for the question that goes with the files
let pending = [];      // files attached to the message being written
let reading = 0;       // files still being read

const sizeLabel = (b) => (b < 1024 ? `${b} B` : b < 1048576 ? `${Math.round(b / 1024)} KB` : `${(b / 1048576).toFixed(1)} MB`);
const canSend = () => !reading && (!!input.value.trim() || pending.length > 0);
// LM Studio's models are counted with Qwen's tokenizer: exact for Qwen models, close for others.
const tokenizer = () => loadTokenizer(isLms(model) ? 'qwen' : model);

async function pdfText(file) {
  const pdfjs = await import(`${PDFJS}/pdf.min.js`);
  pdfjs.GlobalWorkerOptions.workerSrc = `${PDFJS}/pdf.worker.min.js`;
  const doc = await pdfjs.getDocument({ data: new Uint8Array(await file.arrayBuffer()) }).promise;
  const pages = [];
  for (let n = 1; n <= Math.min(doc.numPages, 60); n++) {
    const content = await (await doc.getPage(n)).getTextContent();
    pages.push(content.items.map((it) => it.str + (it.hasEOL ? '\n' : ' ')).join('').replace(/[ \t]+\n/g, '\n').trim());
  }
  const count = doc.numPages;
  await doc.destroy();
  return { text: pages.join('\n\n'), pages: count };
}

// Read a file to text. Throws a plain-words error for files it can't read.
async function readFile(file) {
  const isPdf = file.type === 'application/pdf' || /\.pdf$/i.test(file.name);
  if (isPdf) {
    if (file.size > 25 * 1048576) throw new Error(`${file.name} is over 25 MB.`);
    const r = await pdfText(file);
    if (!r.text.trim()) throw new Error(`${file.name} has no text to read (it may be a scan, which is only pictures).`);
    return r;
  }
  if (TEXT_EXT.test(file.name) || file.type.startsWith('text/') || file.type === 'application/json') {
    if (file.size > 5 * 1048576) throw new Error(`${file.name} is over 5 MB.`);
    const text = (await file.text()).replace(/\r\n?/g, '\n').trim();
    if (!text) throw new Error(`${file.name} is empty.`);
    return { text };
  }
  if (/\.(docx?|odt|rtf|pages)$/i.test(file.name)) throw new Error(`${file.name}: Word files can't be read yet. Save it as PDF or .txt first.`);
  if (file.type.startsWith('image/')) throw new Error(`${file.name}: this chat model can't see pictures. Pick an LM Studio model marked "Sees images".`);
  throw new Error(`${file.name}: only text and PDF files can be attached.`);
}

// Cut text to fit `room` tokens, keeping the start.
function cutToFit(tok, text, room) {
  let t = text;
  for (let i = 0; i < 6; i++) {
    const n = tok.encode(t).length;
    if (n <= room) return { text: t, tokens: n };
    t = t.slice(0, Math.floor(t.length * (room / n) * 0.97));
  }
  return { text: t, tokens: tok.encode(t).length };
}

async function addFiles(list) {
  const files = [...list];
  if (!files.length || answering) return;
  reading += files.length;
  $('send').disabled = true;
  // A model restored from last visit doesn't know yet whether it sees images until LM Studio answers.
  if (isLms(model) && !sees() && files.some((f) => f.type.startsWith('image/'))) await refreshLms();
  const placeholders = files.map((f) => ({ name: f.name, size: f.size, loading: true }));
  pending.push(...placeholders);
  renderAttached();
  const tok = await tokenizer().catch(() => null);
  for (const [i, file] of files.entries()) {
    const ph = placeholders[i];
    try {
      if (file.type.startsWith('image/') && sees()) {
        Object.assign(ph, { loading: false, ...(await readImage(file)), tokens: IMAGE_TOKENS });
        continue;
      }
      const { text, pages } = await readFile(file);
      if (!tok) throw new Error("the model's tokenizer didn't load, so the file can't be measured.");
      const base = countTokens(tok, []);
      const others = pending.filter((f) => f !== ph && !f.loading).reduce((n, f) => n + f.tokens + 20, 0);
      const room = ctx() - ANSWER_TOKENS - base - FILE_ROOM - others - 20;
      if (room < 200) throw new Error(`No room left for ${file.name}: the attached files already fill the model's memory.`);
      const full = tok.encode(text).length;
      const fit = full > room ? cutToFit(tok, text, room) : { text, tokens: full };
      Object.assign(ph, { loading: false, text: fit.text, tokens: fit.tokens, pages,
        cut: full > room ? Math.max(1, Math.round((fit.text.length / text.length) * 100)) : 0 });
    } catch (err) {
      pending = pending.filter((f) => f !== ph);
      noteTurn(err.message.startsWith(file.name) || err.message.startsWith('No room') ? err.message : `${file.name}: ${err.message}`, 'err');
    } finally {
      reading--;
      renderAttached();
    }
  }
  $('send').disabled = answering ? false : !canSend();
  updateMeter();
  input.focus();
}

function fileChip(f, onRemove) {
  const li = el('li', `file-chip${f.loading ? ' loading' : ''}${f.cut ? ' cut' : ''}`);
  const icon = el('span', `fc-icon${f.image ? ' fc-thumb' : ''}`);
  if (f.image) { const img = el('img'); img.src = f.image; img.alt = ''; icon.append(img); } else icon.innerHTML = ICON.file;
  const txt = el('span', 'fc-text');
  txt.append(el('span', 'fc-name', f.name));
  const bits = f.loading ? ['Reading…'] : f.image ? ['Image', f.w ? `${f.w}×${f.h}` : null, sizeLabel(f.size)].filter(Boolean) : [sizeLabel(f.size), f.pages ? `${f.pages} page${f.pages === 1 ? '' : 's'}` : null, `${(f.tokens ?? 0).toLocaleString()} tokens`].filter(Boolean);
  txt.append(el('span', 'fc-meta', bits.join(' · ')));
  if (f.cut) txt.append(el('span', 'fc-cut', `Too long: only the first ${f.cut}% fits`));
  li.title = f.cut ? `Only the first ${f.cut}% of ${f.name} fits in the model's memory, so the rest is left out.` : f.name;
  li.append(icon, txt);
  if (onRemove) {
    const x = el('button', 'fc-x');
    x.type = 'button';
    x.setAttribute('aria-label', `Remove ${f.name}`);
    x.innerHTML = ICON.x;
    x.onclick = onRemove;
    li.append(x);
  }
  return li;
}

function renderAttached() {
  const ul = $('attached');
  ul.replaceChildren(...pending.map((f) => fileChip(f, f.loading ? null : () => {
    pending = pending.filter((x) => x !== f);
    renderAttached();
    $('send').disabled = !answering && !canSend();
    updateMeter();
  })));
  ul.hidden = !pending.length;
}

$('attach').onclick = () => $('file').click();
$('file').onchange = () => { addFiles($('file').files); $('file').value = ''; };
input.addEventListener('paste', (e) => { if (e.clipboardData?.files.length) { e.preventDefault(); addFiles(e.clipboardData.files); } });
let dragDepth = 0;
const hasFiles = (e) => [...(e.dataTransfer?.types ?? [])].includes('Files');
document.addEventListener('dragenter', (e) => { if (hasFiles(e)) { dragDepth++; $('drop').hidden = false; } });
document.addEventListener('dragleave', (e) => { if (hasFiles(e) && --dragDepth <= 0) { dragDepth = 0; $('drop').hidden = true; } });
document.addEventListener('dragover', (e) => { if (hasFiles(e)) e.preventDefault(); });
document.addEventListener('drop', (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  dragDepth = 0;
  $('drop').hidden = true;
  addFiles(e.dataTransfer.files);
});

// ---------- context meter ----------
// How much of the model's memory this chat uses: everything sent with the next message, and the
// part kept free for the answer. When the chat no longer fits, the oldest messages are left out,
// and a line in the thread shows where the model's memory now starts.
let meterRun = 0, meterTimer = null;
const meterSoon = () => { clearTimeout(meterTimer); meterTimer = setTimeout(updateMeter, 250); };

async function updateMeter() {
  const run = ++meterRun;
  let tok;
  try { tok = await tokenizer(); } catch { $('meter').hidden = true; return; }
  if (run !== meterRun) return;
  const sum = summaryOf(current), upto = sum?.upto ?? 0, system = systemFor(current);
  const msgs = liveMessages(current).map(forModel);
  const draft = input.value.trim(), ready = pending.filter((f) => !f.loading);
  const withDraft = !!(draft || ready.length) && !/^\/\w*$/.test(draft);
  if (withDraft) msgs.push(forModel({ role: 'user', content: draft, files: ready }));
  const fit = fitMessages(tok, msgs, { system, contextTokens: ctx() });
  const used = fit.tokens;
  const firstKept = upto + msgs.length - fit.messages.length;

  $('mUsed').style.width = `${Math.min(100, (used / ctx()) * 100)}%`;
  $('mAnswer').style.width = `${(ANSWER_TOKENS / ctx()) * 100}%`;
  const pct = Math.round((used / fit.budget) * 100);
  const meter = $('meter');
  meter.hidden = false;
  meter.dataset.state = !fit.fits ? 'over' : fit.dropped ? 'full' : pct >= 75 ? 'high' : 'ok';
  $('meterText').textContent = !fit.fits
    ? `Too long: ${used.toLocaleString()} / ${fit.budget.toLocaleString()} tokens`
    : `${used.toLocaleString()} / ${ctx().toLocaleString()} tokens${fit.dropped ? ` · ${fit.dropped} older message${fit.dropped === 1 ? '' : 's'} left out` : ''}`;

  const fileTokens = [...(current?.messages ?? []).slice(firstKept), ...(withDraft ? [{ files: ready }] : [])]
    .flatMap((m) => m.files ?? []).reduce((n, f) => n + (f.tokens || 0), 0);
  const base = countTokens(tok, []);
  const sumTokens = countTokens(tok, [], { system }) - base;
  const compactable = (current?.messages.length ?? 0) - KEEP_RECENT - upto >= 2;
  const now = el('button', 'meter-btn', 'Compact now');
  now.type = 'button';
  now.disabled = !compactable || answering;
  now.title = compactable ? 'Summarise the older messages to free up memory (/compact)' : 'The chat is still too short to compact.';
  now.onclick = () => { $('meterInfo').hidden = true; runCompact(); };
  const auto = el('label', 'meter-auto');
  const box = el('input');
  box.type = 'checkbox';
  box.checked = autoCompact();
  box.onchange = () => { localStorage.setItem(AUTO, box.checked ? 'on' : 'off'); updateMeter(); };
  auto.append(box, document.createTextNode(' Auto-compact when memory is full'));
  const actions = el('div', 'meter-actions');
  actions.append(now, auto);
  $('meterInfo').replaceChildren(
    el('p', null, `The model keeps up to ${ctx().toLocaleString()} tokens in mind at once (about ${(Math.round(ctx() * 0.75 / 100) * 100).toLocaleString()} words). ${isLms(model) ? 'That is the context LM Studio loads it with.' : 'The limit keeps a mid-range computer safe.'}`),
    breakdown([
      ['Instructions', base],
      ...(sum ? [['Summary of earlier messages', sumTokens]] : []),
      ['Chat', Math.max(0, used - base - sumTokens - fileTokens)],
      ['Attached files', fileTokens],
      ['Kept for the answer', ANSWER_TOKENS],
      ['Free', Math.max(0, fit.budget - used)],
    ]),
    el('p', null, fit.dropped
      ? `This chat is longer than that, so ${fit.dropped} older message${fit.dropped === 1 ? ' is' : 's are'} no longer sent. ${autoCompact() ? 'The next message summarises them first.' : 'Compact now to keep them as a summary.'}`
      : autoCompact()
        ? 'When the chat fills up, its older messages are summarised automatically. Type /compact to do it now.'
        : 'When the chat fills up, its oldest messages are left out. Type /compact to summarise them instead.'),
    actions,
  );

  // the "memory starts here" line
  $('thread').querySelector('.ctx-cut')?.remove();
  if (fit.dropped && current?.messages.length && firstKept > upto) {
    const line = el('li', 'ctx-cut', firstKept >= current.messages.length
      ? 'The model no longer sees any message above. Only your next message fits.'
      : 'Messages above this line are no longer sent to the model.');
    const at = $('thread').querySelector(`.turn[data-i="${firstKept}"]`);
    if (at) at.before(line); else $('thread').append(line);
  }
}

function breakdown(rows) {
  const dl = el('dl', 'meter-rows');
  for (const [k, v] of rows) dl.append(el('dt', null, k), el('dd', null, v.toLocaleString()));
  return dl;
}

$('meterText').onclick = () => {
  const open = $('meterInfo').hidden;
  $('meterInfo').hidden = !open;
  $('meterText').setAttribute('aria-expanded', String(open));
};
document.addEventListener('click', (e) => {
  if (!e.target.closest('.meter')) { $('meterInfo').hidden = true; $('meterText').setAttribute('aria-expanded', 'false'); }
});

// ---------- go ----------
if (location.protocol === 'file:') noteTurn('Open this page through a web server (like WPRack), not as a file.', 'err');
renderPicker();
setStatus('idle', 'Not loaded');
if (mobile()) $('app').classList.remove('side-shown');
{ // reopen the chat in the address, if it's still there
  const c = chatFromUrl();
  if (c) openChat(c, { url: false });
  else { newChat({ url: false }); setUrl(null, false); } // a deleted chat's address: just drop it
}
setTimeout(maybeWarm, 300); // after the first paint
refreshLms();
