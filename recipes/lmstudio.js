// Chat through LM Studio's local server: the model runs in the LM Studio app on this computer, not in
// the browser, so it can use the GPU natively and models too big for a browser.
//
// Use it:
//   import { listModels, chat } from './lmstudio.js';
//   const models = await listModels();                    // [{ id: 'qwen2.5-coder-3b-instruct', context: 8192, … }]
//   const text = await chat(models[0].id, [{ role: 'user', content: 'Hi' }], { onToken: (t) => show(t) });
//
// Needs: LM Studio's server running with CORS on, so a web page may call it
// (Developer tab › Settings › Enable CORS, or `lms server start --cors`).
// LM Studio loads a model by itself on its first request, with that model's own settings.

// LM Studio on the computer that serves this page, so another PC on the network reaches it too.
// For that, LM Studio has to listen on the network (`lms server start --bind 0.0.0.0 --cors`).
export const LMS = `http://${globalThis.location?.hostname || 'localhost'}:1234`;

// The chat models LM Studio has downloaded. Throws when the server can't be reached.
// context: the tokens the model is loaded with, or what LM Studio loads it with by default (4,096).
export async function listModels() {
  const r = await fetch(`${LMS}/api/v0/models`, { signal: AbortSignal.timeout(3000) });
  if (!r.ok) throw new Error(`LM Studio answered ${r.status}.`);
  const { data } = await r.json();
  return data
    .filter((m) => m.type === 'llm' || m.type === 'vlm')
    .map((m) => ({
      id: m.id,
      loaded: m.state === 'loaded',
      context: m.loaded_context_length ?? Math.min(m.max_context_length ?? 4096, 4096),
      quant: m.quantization,
      vision: m.type === 'vlm' || !!m.capabilities?.includes('vision'), // can be sent images
    }));
}

// Stream an answer. messages: [{ role: 'system' | 'user' | 'assistant', content }]; for a vision model a
// message's content can also be [{ type: 'text', text }, { type: 'image_url', image_url: { url: dataUrl } }].
// onToken gets each new piece of text; signal (an AbortSignal) stops it. Returns the whole answer.
// Sampling is left to LM Studio, which uses the settings saved for that model.
export async function chat(id, messages, { signal, onToken, onStart, maxTokens } = {}) {
  const r = await fetch(`${LMS}/v1/chat/completions`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    signal,
    body: JSON.stringify({ model: id, messages, stream: true, ...(maxTokens ? { max_tokens: maxTokens } : {}) }),
  });
  if (!r.ok) {
    let msg = `LM Studio answered ${r.status}.`;
    try { msg = (await r.json()).error?.message ?? msg; } catch {}
    throw new Error(msg);
  }
  onStart?.();
  const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
  let buf = '', text = '';
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return text;
    buf += value;
    let nl;
    while ((nl = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, nl).trim();
      buf = buf.slice(nl + 1);
      if (!line.startsWith('data:')) continue;
      const data = line.slice(5).trim();
      if (data === '[DONE]') return text;
      let j;
      try { j = JSON.parse(data); } catch { continue; }
      if (j.error) throw new Error(j.error.message ?? String(j.error));
      const piece = j.choices?.[0]?.delta?.content;
      if (piece) { text += piece; onToken?.(piece); }
    }
  }
}
