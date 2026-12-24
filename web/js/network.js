// The walking network, without a machine-learning library.
//
// The .onnx file holds a small fully connected network: normalise the input, three hidden layers,
// one output layer. Loading ONNX Runtime for that would cost 15 MB, so this file reads the weights
// itself (an .onnx file is a Protocol Buffers message) and multiplies the matrices.

/** Yields [field number, value] for each entry of a Protocol Buffers message. */
function* fields(bytes) {
  let at = 0;
  const varint = () => {
    let value = 0;
    for (let scale = 1; ; scale *= 128) {
      const byte = bytes[at++];
      value += (byte & 127) * scale;
      if (byte < 128) return value;
    }
  };
  while (at < bytes.length) {
    const key = varint();
    const wireType = key & 7;
    if (wireType === 0) yield [key >> 3, varint()];
    else {
      const length = wireType === 2 ? varint() : wireType === 1 ? 8 : 4;
      yield [key >> 3, bytes.subarray(at, (at += length))];
    }
  }
}

/** All weights of an ONNX file: name -> numbers. */
function readWeights(bytes) {
  const [GRAPH, INITIALIZER, NAME, RAW_DATA] = [7, 5, 8, 9]; // field numbers in onnx.proto
  const weights = new Map();
  for (const [modelField, graph] of fields(bytes)) {
    if (modelField !== GRAPH) continue;
    for (const [graphField, tensor] of fields(graph)) {
      if (graphField !== INITIALIZER) continue;
      const entry = new Map(fields(tensor));
      const name = new TextDecoder().decode(entry.get(NAME));
      weights.set(name, new Float32Array(entry.get(RAW_DATA).slice().buffer));
    }
  }
  return weights;
}

export class WalkingNetwork {
  constructor(onnxBytes) {
    const all = [...readWeights(onnxBytes)];
    const find = (part) => all.find(([name]) => name.includes(part))[1];
    this.mean = find("/sub/");
    this.scale = find("truediv_recip"); // 1 / standard deviation
    this.layers = [0, 1, 2, 3].map((i) => ({
      weights: find(`hidden_${i}_1/Cast`), // inputs x outputs
      bias: find(`hidden_${i}_1/BiasAdd`),
    }));
  }

  run(observation) {
    let x = Float32Array.from(observation, (value, i) => (value - this.mean[i]) * this.scale[i]);
    for (const { weights, bias } of this.layers) {
      const y = Float32Array.from(bias);
      for (let i = 0, w = 0; i < x.length; i++) {
        const input = x[i];
        for (let j = 0; j < y.length; j++, w++) y[j] += input * weights[w];
      }
      const isHidden = weights !== this.layers.at(-1).weights;
      if (isHidden) for (let j = 0; j < y.length; j++) y[j] /= 1 + Math.exp(-y[j]); // swish
      x = y;
    }
    // The second half of the output is only needed for training.
    return x.slice(0, x.length / 2).map(Math.tanh);
  }
}
