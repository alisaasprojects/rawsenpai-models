# RawSenpai detector models

The text detection model files that the RawSenpai browser extension loads, and the script that
produces them from the published model.

The model is [comic-text-detector](https://github.com/dmMaze/comic-text-detector) by dmMaze,
licensed under the GNU General Public License, version 3 (see `LICENSE`). The files here are that
model converted to ONNX and trimmed to the outputs the extension reads, with the weights otherwise
unchanged:

| File | Outputs kept | Size |
|-|-|-|
| `models/comic-text-detector-blk.onnx` | text blocks (`blk`), fp32, for the CPU detector | 29 MB |
| `models/comic-text-detector-blkseg-fp16.onnx` | text blocks and text mask (`blk`, `seg`), fp16, for the GPU detector | 39 MB |

## Reproducing the files

`scripts/fetch-model.mjs` downloads the published ONNX conversions, checks their SHA-256, and writes
the trimmed graphs with `scripts/prune-onnx.mjs`, a dependency-free pruner on the ONNX protobuf wire
format that keeps only the nodes, initializers and value infos the wanted outputs need.

```
node scripts/fetch-model.mjs
```

The sources it fetches:

- fp32: https://huggingface.co/mayocream/comic-text-detector-onnx (`comic-text-detector.onnx`)
- fp16: https://huggingface.co/LunarOilRig/comic-text-onnx-fp16 (`comic-text-detector-fp16.onnx`)

The script writes to `public/models/` relative to its parent folder, as it does inside the extension's
source tree; run it from a checkout of this repository and the files land in `public/models/` here.

## Licence

The model files and the scripts in this repository are under the GNU General Public License, version
3, the licence of comic-text-detector. The RawSenpai extension loads the model files as data and is a
separate work.
