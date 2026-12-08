/* Dump per-hop engine masks for offline analysis/training.
 * Usage: node ci/eval/dump-masks.mjs <safi_dsp.mjs> <corpusDir> [idPrefix]
 * Writes <case>/masks.bin (mid[513], side[513], gtcrn48[513] per hop)
 * and <case>/masks.json. CI/eval only; never shipped. */
import { readdirSync, readFileSync, writeFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { readWav } from './wav.mjs';

const jsPath = process.argv[2] || 'build-wasm/safi_dsp.mjs';
const outDir = process.argv[3] || 'ci/eval/out';
const filter = process.argv[4] || '';
const BLOCK = 256;
const BINS = 513;

const factory = (await import(pathToFileURL(jsPath).href)).default;
const mod = await factory();
const heap = () => mod.HEAPF32 ?? new Float32Array(mod.wasmMemory.buffer);

const cases = readdirSync(outDir, { withFileTypes: true })
  .filter((e) => e.isDirectory())
  .map((e) => e.name)
  .filter((name) => existsSync(join(outDir, name, 'meta.json')))
  .filter((name) => !filter || name.includes(filter))
  .sort();

for (const id of cases) {
  const mix = readWav(join(outDir, id, 'mix.wav'));
  const frames = mix.frames;
  const channels = mix.channels;
  const dsp = mod._safi_dsp_create(mix.sampleRate, channels);
  if (!dsp) throw new Error('create failed for ' + id);
  mod._safi_dsp_set_mode(dsp, 1);
  mod._safi_dsp_set_strength(dsp, 1);
  mod._safi_dsp_set_profile(dsp, 0);
  mod._safi_dsp_set_ducking(dsp, 1);
  if (typeof mod._safi_dsp_set_music_preserve === 'function') {
    mod._safi_dsp_set_music_preserve(dsp, 0);
  }
  const inPtr = mod._malloc(BLOCK * channels * 4);
  const outPtr = mod._malloc(BLOCK * channels * 4);
  const maskPtr = mod._malloc(3 * BINS * 4);
  const blocks = Math.ceil(frames / BLOCK);
  const masks = new Float32Array(blocks * 3 * BINS);
  let offset = 0;
  let b = 0;
  while (offset < frames) {
    const block = Math.min(BLOCK, frames - offset);
    let h = heap();
    const inBase = inPtr >> 2;
    for (let i = 0; i < block * channels; i += 1) h[inBase + i] = mix.samples[offset * channels + i];
    const processed = mod._safi_dsp_process(dsp, inPtr, outPtr, block);
    if (processed !== block) throw new Error('process failed at ' + offset);
    mod._safi_dsp_debug_copy_masks(dsp, maskPtr, maskPtr + BINS * 4, maskPtr + 2 * BINS * 4, BINS);
    h = heap();
    const base = maskPtr >> 2;
    masks.set(h.subarray(base, base + 3 * BINS), b * 3 * BINS);
    offset += block;
    b += 1;
  }
  mod._free(inPtr); mod._free(outPtr); mod._free(maskPtr);
  mod._safi_dsp_destroy(dsp);
  writeFileSync(join(outDir, id, 'masks.bin'), Buffer.from(masks.buffer));
  writeFileSync(join(outDir, id, 'masks.json'), JSON.stringify({ id, blocks: b, bins: BINS, block: BLOCK, channels, sampleRate: mix.sampleRate, latency: 1024 }, null, 2));
  console.log('masks: ' + id + ' blocks=' + b);
}
