/* Real-audio evaluation corpus.
 *
 * The committed material under ci/eval/real/ is real human voice and real
 * music (CC0 stems from Software-Entwicklungskit's "Everything is Free",
 * plus a free Quran recitation). This script materialises those cases into
 * <outDir>/ and derives two edge cases (mono and 44.1 kHz) from a real song.
 * No oscillators or synthetic instruments are used for the quality gate.
 *
 * Runs on GitHub Actions only: node ci/eval/corpus.mjs <outDir>
 */
import { copyFileSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { readWav, writeWav16 } from './wav.mjs';

const ROOT = new URL('.', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
const REAL = join(ROOT, 'real');
const outDir = process.argv[2] || join(ROOT, 'out');

rmSync(outDir, { recursive: true, force: true });
mkdirSync(outDir, { recursive: true });

function copyCase(id) {
  const src = join(REAL, id);
  const dst = join(outDir, id);
  mkdirSync(dst, { recursive: true });
  for (const name of ['mix.wav', 'speech.wav', 'music.wav', 'meta.json']) {
    if (existsSync(join(src, name))) copyFileSync(join(src, name), join(dst, name));
  }
  return JSON.parse(readFileSync(join(dst, 'meta.json'), 'utf8'));
}

function mono(samples, channels) {
  if (channels === 1) return samples;
  const frames = Math.floor(samples.length / channels);
  const out = new Float32Array(frames);
  for (let i = 0; i < frames; i += 1) {
    let sum = 0;
    for (let c = 0; c < channels; c += 1) sum += samples[i * channels + c];
    out[i] = sum / channels;
  }
  return out;
}

function resampleLinear(samples, channels, from, to) {
  const frames = Math.floor(samples.length / channels);
  const outFrames = Math.max(1, Math.floor((frames * to) / from));
  const out = new Float32Array(outFrames * channels);
  for (let i = 0; i < outFrames; i += 1) {
    const src = (i * from) / to;
    const i0 = Math.min(frames - 1, Math.floor(src));
    const i1 = Math.min(frames - 1, i0 + 1);
    const t = src - i0;
    for (let c = 0; c < channels; c += 1) {
      out[i * channels + c] = samples[i0 * channels + c] * (1 - t) +
        samples[i1 * channels + c] * t;
    }
  }
  return out;
}

const cases = [];
for (const entry of readdirSync(REAL, { withFileTypes: true })) {
  if (!entry.isDirectory()) continue;
  if (!existsSync(join(REAL, entry.name, 'meta.json'))) continue;
  cases.push(copyCase(entry.name));
}

/* Edge case 1: real song downmixed to mono. */
{
  const id = 'edge_real_mono';
  const src = join(REAL, 'real_song_lithium');
  const dst = join(outDir, id);
  mkdirSync(dst, { recursive: true });
  const meta = JSON.parse(readFileSync(join(src, 'meta.json'), 'utf8'));
  for (const stem of ['mix', 'speech', 'music']) {
    const w = readWav(join(src, stem + '.wav'));
    writeWav16(join(dst, stem + '.wav'), 1, w.sampleRate, mono(w.samples, w.channels));
  }
  writeFileSync(join(dst, 'meta.json'), JSON.stringify({ ...meta, id, channels: 1, channelsNote: 'real song downmixed to mono' }, null, 2) + '\n');
  cases.push({ ...meta, id, channels: 1 });
}

/* Edge case 2: real song resampled to 44.1 kHz. */
{
  const id = 'edge_real_44k';
  const src = join(REAL, 'real_song_lithium');
  const dst = join(outDir, id);
  mkdirSync(dst, { recursive: true });
  const meta = JSON.parse(readFileSync(join(src, 'meta.json'), 'utf8'));
  const target = 44100;
  for (const stem of ['mix', 'speech', 'music']) {
    const w = readWav(join(src, stem + '.wav'));
    writeWav16(join(dst, stem + '.wav'), w.channels, target,
      resampleLinear(w.samples, w.channels, w.sampleRate, target));
  }
  writeFileSync(join(dst, 'meta.json'), JSON.stringify({ ...meta, id, sampleRate: target, sampleRateNote: 'real song resampled to 44.1 kHz' }, null, 2) + '\n');
  cases.push({ ...meta, id, sampleRate: target });
}

writeFileSync(join(outDir, 'corpus.json'), JSON.stringify({ schema: 2, source: 'real CC0 stems + free Quran recitation', cases }, null, 2) + '\n');
console.log('corpus: ' + cases.length + ' real cases -> ' + outDir);
for (const c of cases) console.log('  ' + c.id + ' (' + c.category + ')');
