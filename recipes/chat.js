// Chat with a small language model, in the browser. No server: nothing you type leaves the computer.
//
// Use it:
//   import { reply } from './chat.js';
//   const messages = [{ role: 'user', content: 'What is WordPress?' }];
//   const answer = await reply(messages);                       // 'WordPress is a free tool for…'
//   messages.push({ role: 'assistant', content: answer });      // keep the conversation going
//
// Needs: a page served over http(s) (not opened as a file). The GPU path needs https or localhost.
// The models are small on purpose, so a mid-range computer can run them:
//   qwen  Qwen2.5 0.5B Instruct  about 2 GB on the GPU, 512 MB on the CPU (once). Many languages.
//   smol  SmolLM2 360M Instruct  about 1.45 GB on the GPU, 365 MB on the CPU (once). English, lightest.
//   coder Qwen2.5-Coder 3B Instruct  about 3.2 GB, GPU only (the CPU build doesn't fit in browser memory). Best for code.
// After the first download the browser loads the model from its cache.
//
// Context: each reply sees at most CONTEXT_TOKENS tokens (the conversation plus the answer). The
// models can take far more, but reading the prompt takes time on every reply: about 30 ms a token
// on a desktop CPU, so 1,650 prompt tokens is ~50 s before the first word. In testing a 3,400-token
// prompt hung the GPU and Chrome switched WebGPU off until restart. 2,048 keeps both safe.
// The oldest messages are left out first: fitMessages() says which ones are sent.

import { pipeline, AutoTokenizer, TextStreamer, StoppingCriteria, TemperatureLogitsWarper } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.1';

export const MODELS = {
  qwen: 'onnx-community/Qwen2.5-0.5B-Instruct',
  smol: 'HuggingFaceTB/SmolLM2-360M-Instruct',
  coder: 'onnx-community/Qwen2.5-Coder-3B-Instruct',
};
const GPU_ONLY = ['coder'];
export const SYSTEM = 'You are a helpful assistant. Answer clearly and briefly. When the user shares a file, answer from its contents.';
export const CONTEXT_TOKENS = 3048; // conversation + answer
export const ANSWER_TOKENS = 800;   // room compact keeps free for the answer; not a cap, answers run until the model ends them

let chat, loadedOn, loadedModel;

// Load a model once. model: 'qwen' (default), 'smol' or 'coder'. device: 'webgpu' or 'wasm' (CPU); picked for you if left out.
export async function load({ model = 'qwen', device, onProgress } = {}) {
  if (!MODELS[model]) throw new Error(`Unknown model "${model}". Use ${Object.keys(MODELS).join(' or ')}.`);
  if (chat && loadedModel === model) return { device: loadedOn, model };
  if (chat) { await chat.dispose().catch(() => {}); chat = null; }
  const gpu = navigator.gpu ? await navigator.gpu.requestAdapter().catch(() => null) : null;
  device ??= gpu ? 'webgpu' : 'wasm';
  if (device !== 'webgpu' && GPU_ONLY.includes(model)) throw new Error('This model needs WebGPU, and this browser has none. Pick a smaller model.');
  // On the GPU the small models run at full precision: 4-bit weights left Qwen 0.5B writing doubled
  // words and loops ("GiveGiveGive"). Not fp16 or q4f16: half-precision maths overflows on some GPUs.
  // The 3B coder is too big for that and copes with 4-bit. 8-bit on the CPU.
  const dtype = device !== 'webgpu' ? 'q8' : GPU_ONLY.includes(model) ? 'q4' : 'fp32';
  chat = await pipeline('text-generation', MODELS[model], { device, dtype, progress_callback: onProgress });
  loadedOn = device;
  loadedModel = model;
  return { device, model };
}

// Just the tokenizer (a few MB), for counting tokens on the page without loading the model.
const tokenizers = {};
export function loadTokenizer(model = 'qwen') {
  return (tokenizers[model] ??= AutoTokenizer.from_pretrained(MODELS[model]));
}

// How many tokens these messages take, as the model sees them (chat template included).
export function countTokens(tokenizer, messages, { system = SYSTEM } = {}) {
  const ids = tokenizer.apply_chat_template([{ role: 'system', content: system }, ...messages],
    { tokenize: true, add_generation_prompt: true, return_tensor: false });
  return ids.length;
}

// The latest messages that fit in the context, oldest left out first.
// Returns { messages, dropped, tokens, budget }. The last message is always kept; fits is false when
// even it alone is too long.
export function fitMessages(tokenizer, messages, { system = SYSTEM, contextTokens = CONTEXT_TOKENS, maxTokens = ANSWER_TOKENS } = {}) {
  const budget = contextTokens - maxTokens;
  const kept = [];
  let tokens = countTokens(tokenizer, [], { system });
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = { role: messages[i].role, content: messages[i].content };
    const t = countTokens(tokenizer, [m, ...kept], { system });
    if (kept.length && t > budget) break;
    kept.unshift(m);
    tokens = t;
  }
  return { messages: kept, dropped: messages.length - kept.length, tokens, budget, fits: tokens <= budget };
}

// Answer the conversation. messages: [{ role: 'user' | 'assistant', content }], the last from the user.
// onProgress gets { status: 'token', text } for each new piece of the answer, so it can be shown as it's written.
export async function reply(messages, { model = 'qwen', system = SYSTEM, maxTokens = ANSWER_TOKENS, contextTokens = CONTEXT_TOKENS, onProgress } = {}) {
  await load({ model, onProgress });
  const fit = fitMessages(chat.tokenizer, messages, { system, contextTokens, maxTokens });
  if (!fit.fits) throw new Error(`The message is too long: ${fit.tokens} tokens, and at most ${fit.budget} fit.`);
  const streamer = new TextStreamer(chat.tokenizer, {
    skip_prompt: true,
    skip_special_tokens: true,
    callback_function: (text) => onProgress?.({ status: 'token', text }),
  });
  const out = await chat([{ role: 'system', content: system }, ...fit.messages], {
    // No cap of our own: only the model's own maximum length, or a loop, can stop it.
    max_new_tokens: (chat.model.config.max_position_embeddings ?? 32768) - fit.tokens,
    // Qwen's recommended settings. transformers.js 3.7.1 ignores temperature and top_p when sampling,
    // so temperature goes in as a processor; top_k it does apply.
    do_sample: true,
    top_k: 20,
    logits_processor: [new TemperatureLogitsWarper(0.7)],
    repetition_penalty: 1.05,
    stopping_criteria: new LoopStop(fit.tokens),
    streamer,
  });
  return out[0].generated_text.at(-1).content.trim();
}

// Ends an answer stuck in a loop: the last LOOP_TOKENS generated tokens repeat with a period of
// 1-64 tokens ("GiveGiveGive", "of the file size of the file size"). Long enough that a code block's
// repeated lines don't trip it.
const LOOP_TOKENS = 80;
class LoopStop extends StoppingCriteria {
  constructor(promptTokens) { super(); this.start = promptTokens; }
  _call(inputIds) {
    return inputIds.map((ids) => {
      const n = ids.length;
      if (n - this.start < LOOP_TOKENS + 1) return false;
      for (let p = 1; p <= 64; p++) {
        const need = Math.max(LOOP_TOKENS, 3 * p);
        if (n - this.start < need + p) break;
        let run = 0;
        while (run < need && ids[n - 1 - run] === ids[n - 1 - run - p]) run++;
        if (run >= need) return true;
      }
      return false;
    });
  }
}

// ---------- compacting ----------
// Shrink a long chat: the model rewrites its older messages as a short summary, which then rides
// along in the system prompt instead of the messages themselves. A small model's summary loses
// detail and can add things, so show it to the person and let them correct it.
export const SUMMARY_TOKENS = 260;
const SUMMARY_SYSTEM = 'You write accurate, short summaries of conversations. Never add anything that was not said.';

export function summaryMessages(transcript, previous) {
  const prompt = (previous ? `Summary so far:\n${previous}\n\n` : '')
    + `Conversation${previous ? ' since then' : ''}:\n${transcript}\n\n`
    + 'Write one summary of the whole conversation as short bullet points, under 150 words. '
    + 'Keep names, numbers, dates, decisions, open questions and the key facts from shared files. Only include what was actually said.';
  return [{ role: 'system', content: SUMMARY_SYSTEM }, { role: 'user', content: prompt }];
}

// Tokens a summarize() call takes before its answer, so callers can split a long chat into parts.
export function countSummaryPrompt(tokenizer, transcript, previous = '') {
  return tokenizer.apply_chat_template(summaryMessages(transcript, previous),
    { tokenize: true, add_generation_prompt: true, return_tensor: false }).length;
}

// The system prompt with a summary of the earlier conversation in it.
export function withSummary(system, summary) {
  return summary ? `${system}\n\nSummary of the earlier part of this conversation (those messages are no longer shown to you):\n${summary}` : system;
}

// Summarise a transcript ("User: …\n\nAssistant: …"), folding in the summary so far.
// onProgress gets { status: 'summary', text } as the summary is written.
export async function summarize(transcript, { model = 'qwen', previous = '', onProgress } = {}) {
  await load({ model, onProgress });
  const messages = summaryMessages(transcript, previous);
  const n = countSummaryPrompt(chat.tokenizer, transcript, previous);
  if (n + SUMMARY_TOKENS > CONTEXT_TOKENS) throw new Error(`Too much to summarise at once: ${n} tokens.`);
  const streamer = new TextStreamer(chat.tokenizer, {
    skip_prompt: true,
    skip_special_tokens: true,
    callback_function: (text) => onProgress?.({ status: 'summary', text }),
  });
  // Small models can get stuck repeating a line; tidySummary() drops the repeats. No stronger penalty:
  // penalties also count the conversation being summarised, so they stop the model copying names,
  // phone numbers and prices exactly (Qwen reads numbers one digit at a time).
  const out = await chat(messages, { max_new_tokens: SUMMARY_TOKENS, do_sample: false, repetition_penalty: 1.05, streamer });
  return tidySummary(out[0].generated_text.at(-1).content, chat.tokenizer);
}

// The prompt for naming a chat from its question and answer.
export function titleMessages(question, answer) {
  const cut = (t, n) => (t.length > n ? `${t.slice(0, n)}…` : t);
  return [
    { role: 'system', content: 'You name conversations. Reply with a title of 2 to 6 words that says what the conversation is about. No quotes, no full stop, nothing else.' },
    { role: 'user', content: `User: ${cut(question, 600)}\n\nAssistant: ${cut(answer, 400)}\n\nTitle:` },
  ];
}

// The model's title, tidied: one line, no quotes, label or full stop. Empty when it isn't usable.
export function cleanTitle(text) {
  let t = (text ?? '').trim().split('\n')[0].replace(/^(title|chat title)\s*:\s*/i, '').replace(/[*_`#]/g, '').trim();
  t = t.replace(/^["'“‘]+|["'”’]+$/g, '').replace(/[.:;,!]+$/, '').trim();
  if (!t || t.split(/\s+/).length > 10) return '';
  return t.length > 48 ? `${t.slice(0, 46).replace(/\s+\S*$/, '')}…` : t;
}

// Name a chat in a few words, from a question and its answer.
export async function title(question, answer, { model = 'qwen', onProgress } = {}) {
  await load({ model, onProgress });
  const out = await chat(titleMessages(question, answer), { max_new_tokens: 16, do_sample: false });
  return cleanTitle(out[0].generated_text.at(-1).content);
}

// Drop repeated lines, and a last line cut off by the length limit.
export function tidySummary(text, tokenizer) {
  let lines = text.trim().split('\n').map((l) => l.trimEnd()).filter(Boolean);
  const seen = new Set();
  lines = lines.filter((l) => { const k = l.replace(/^[-*•\d.)\s]+/, '').toLowerCase(); if (seen.has(k)) return false; seen.add(k); return true; });
  const hitLimit = tokenizer.encode(text).length >= SUMMARY_TOKENS - 2;
  if (hitLimit && lines.length > 1 && !/[.!?)]$/.test(lines.at(-1))) lines.pop();
  return lines.join('\n');
}
