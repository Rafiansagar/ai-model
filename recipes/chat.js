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
//   qwen  Qwen2.5 0.5B Instruct  about 786 MB on the GPU, 512 MB on the CPU (once). Many languages.
//   smol  SmolLM2 360M Instruct  about 388 MB on the GPU, 365 MB on the CPU (once). English, lightest.
// After the first download the browser loads the model from its cache.
//
// Context: each reply sees at most CONTEXT_TOKENS tokens (the conversation plus the answer). The
// models can take far more, but reading the prompt takes time on every reply: about 30 ms a token
// on a desktop CPU, so 1,650 prompt tokens is ~50 s before the first word. In testing a 3,400-token
// prompt hung the GPU and Chrome switched WebGPU off until restart. 2,048 keeps both safe.
// The oldest messages are left out first: fitMessages() says which ones are sent.

import { pipeline, AutoTokenizer, TextStreamer } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.1';

export const MODELS = {
  qwen: 'onnx-community/Qwen2.5-0.5B-Instruct',
  smol: 'HuggingFaceTB/SmolLM2-360M-Instruct',
};
export const SYSTEM = 'You are a helpful assistant. Answer clearly and briefly. When the user shares a file, answer from its contents.';
export const CONTEXT_TOKENS = 2048; // conversation + answer
export const ANSWER_TOKENS = 400;   // kept free for the answer (about 300 words)

let chat, loadedOn, loadedModel;

// Load a model once. model: 'qwen' (default) or 'smol'. device: 'webgpu' or 'wasm' (CPU); picked for you if left out.
export async function load({ model = 'qwen', device, onProgress } = {}) {
  if (!MODELS[model]) throw new Error(`Unknown model "${model}". Use ${Object.keys(MODELS).join(' or ')}.`);
  if (chat && loadedModel === model) return { device: loadedOn, model };
  if (chat) { await chat.dispose().catch(() => {}); chat = null; }
  const gpu = navigator.gpu ? await navigator.gpu.requestAdapter().catch(() => null) : null;
  device ??= gpu ? 'webgpu' : 'wasm';
  // 4-bit weights on the GPU, 8-bit on the CPU. Not q4f16: its half-precision maths overflows on
  // some GPUs and the model answers in garbage.
  const dtype = device === 'webgpu' ? 'q4' : 'q8';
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
    max_new_tokens: maxTokens,
    do_sample: false,
    repetition_penalty: 1.1,
    streamer,
  });
  return out[0].generated_text.at(-1).content.trim();
}
