// Minimal ONNX graph pruner on the protobuf wire format (no dependencies): keeps only the nodes,
// initializers and value infos that the wanted graph outputs need. comic-text-detector computes three
// heads; the Extension reads only `blk`, and dropping the segmentation and line heads cuts the
// file from 94.7 MB to about 29 MB and inference time by two orders of magnitude. Several outputs
// can be kept together (`blk` and `seg`).

function readVarint(buf, pos) {
  let value = 0;
  let shift = 0;
  for (;;) {
    const byte = buf[pos++];
    value += (byte & 0x7f) * 2 ** shift;
    if (byte < 0x80) return [value, pos];
    shift += 7;
  }
}

function writeVarint(value) {
  const out = [];
  while (value >= 0x80) {
    out.push((value % 0x80) | 0x80);
    value = Math.floor(value / 0x80);
  }
  out.push(value);
  return Buffer.from(out);
}

/** Top-level fields of one message: { field, wire, start, end, body: [start, end] for length-delimited }. */
function fields(buf) {
  const out = [];
  let pos = 0;
  while (pos < buf.length) {
    const start = pos;
    const [key, afterKey] = readVarint(buf, pos);
    const field = Math.floor(key / 8);
    const wire = key % 8;
    pos = afterKey;
    let body;
    if (wire === 0) [, pos] = readVarint(buf, pos);
    else if (wire === 1) pos += 8;
    else if (wire === 5) pos += 4;
    else if (wire === 2) {
      const [len, afterLen] = readVarint(buf, pos);
      body = [afterLen, afterLen + len];
      pos = afterLen + len;
    } else throw new Error(`Unsupported wire type ${wire}`);
    out.push({ field, wire, start, end: pos, body });
  }
  return out;
}

const sub = (buf, f) => buf.subarray(f.body[0], f.body[1]);
const strings = (buf, n, field) => fields(sub(buf, n)).filter((f) => f.field === field).map((f) => sub(sub(buf, n), f).toString('utf8'));

function lengthDelimited(field, payload) {
  return Buffer.concat([writeVarint(field * 8 + 2), writeVarint(payload.length), payload]);
}

// Field numbers from onnx.proto.
const MODEL_GRAPH = 7;
const GRAPH = { node: 1, initializer: 5, output: 12, valueInfo: 13 };
const NODE = { input: 1, output: 2 };
const TENSOR_NAME = 8;
const VALUE_INFO_NAME = 1;

/** Keeps what `outputs` needs: one graph output name, or several (an array or a set). */
export function pruneToOutput(model, outputs) {
  const outputNames = new Set(typeof outputs === 'string' ? [outputs] : outputs);
  const modelFields = fields(model);
  const graphField = modelFields.find((f) => f.field === MODEL_GRAPH);
  if (!graphField) throw new Error('No graph in model');
  const graph = sub(model, graphField);
  const graphFields = fields(graph);

  const need = new Set(outputNames);
  const keepNode = new Set();
  const nodes = graphFields.filter((f) => f.field === GRAPH.node);
  for (let i = nodes.length - 1; i >= 0; i--) {
    const n = nodes[i];
    if (strings(graph, n, NODE.output).some((o) => need.has(o))) {
      keepNode.add(n);
      for (const input of strings(graph, n, NODE.input)) need.add(input);
    }
  }

  const kept = graphFields.filter((f) => {
    if (f.field === GRAPH.node) return keepNode.has(f);
    if (f.field === GRAPH.initializer) return need.has(strings(graph, f, TENSOR_NAME)[0]);
    if (f.field === GRAPH.output) return outputNames.has(strings(graph, f, VALUE_INFO_NAME)[0]);
    if (f.field === GRAPH.valueInfo) return need.has(strings(graph, f, VALUE_INFO_NAME)[0]);
    return true;
  });
  const newGraph = Buffer.concat(kept.map((f) => graph.subarray(f.start, f.end)));
  return Buffer.concat(
    modelFields.map((f) => (f === graphField ? lengthDelimited(MODEL_GRAPH, newGraph) : model.subarray(f.start, f.end))),
  );
}
