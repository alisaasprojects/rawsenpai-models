// Downloads the comic-text-detector ONNX weights once into .cache/, verifies them, and writes the pruned
// graphs (still too large to commit) to public/models/ so the build packages them: the text-block-only
// fp32 graph for the CPU detector (about 29 MB), and the text-block plus text-mask fp16 graph for the
// GPU detector (about 39 MB). A model already in place is left as it is.
import { createHash } from 'node:crypto';
import { existsSync } from 'node:fs';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { pruneToOutput } from './prune-onnx.mjs';

const root = path.resolve(import.meta.dirname, '..');
const MODELS = [
  {
    url: 'https://huggingface.co/mayocream/comic-text-detector-onnx/resolve/main/comic-text-detector.onnx',
    sha256: '1a86ace74961413cbd650002e7bb4dcec4980ffa21b2f19b86933372071d718f',
    source: '.cache/comic-text-detector.onnx',
    outputs: 'blk',
    out: 'public/models/comic-text-detector-blk.onnx',
  },
  {
    url: 'https://huggingface.co/LunarOilRig/comic-text-onnx-fp16/resolve/main/comic-text-detector-fp16.onnx',
    sha256: 'af802bfe7644e3ea1d803d06a7c7043f277a5ce89e86ad4502733a64136688a0',
    source: '.cache/comic-text-detector-fp16.onnx',
    outputs: ['blk', 'seg'],
    out: 'public/models/comic-text-detector-blkseg-fp16.onnx',
  },
];

const sha = (buf) => createHash('sha256').update(buf).digest('hex');

for (const m of MODELS) {
  const out = path.join(root, m.out);
  if (existsSync(out)) continue;
  const source = path.join(root, m.source);
  let model = existsSync(source) ? await readFile(source) : null;
  if (!model || sha(model) !== m.sha256) {
    console.log(`Downloading ${path.basename(m.url)}…`);
    const res = await fetch(m.url);
    if (!res.ok) throw new Error(`Model download failed: ${res.status} (${m.url})`);
    model = Buffer.from(await res.arrayBuffer());
    if (sha(model) !== m.sha256) throw new Error(`Model download checksum mismatch (${m.url})`);
    await mkdir(path.dirname(source), { recursive: true });
    await writeFile(source, model);
  }
  const pruned = pruneToOutput(model, m.outputs);
  await mkdir(path.dirname(out), { recursive: true });
  await writeFile(out, pruned);
  console.log(`Saved ${m.out} (${(pruned.length / 1e6).toFixed(1)} MB)`);
}
