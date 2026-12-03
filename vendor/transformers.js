// Transformers.js 3.7.1, served from this site so the pages work with no internet.
// Import from here instead of the CDN; it also points the ONNX runtime at the local copy.
// The runtime's .mjs is renamed .js because nginx serves .mjs with a type browsers won't run.
import { env } from './transformers/3.7.1/transformers.min.js';

export * from './transformers/3.7.1/transformers.min.js';

const here = (file) => new URL(`./transformers/3.7.1/${file}`, import.meta.url).href;
env.backends.onnx.wasm.wasmPaths = { mjs: here('ort-wasm-simd-threaded.jsep.js'), wasm: here('ort-wasm-simd-threaded.jsep.wasm') };
