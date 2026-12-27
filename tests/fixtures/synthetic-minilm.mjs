// SPDX-License-Identifier: MIT
// A SYNTHETIC stand-in for all-MiniLM-L6-v2. It is a real ONNX graph that real
// ONNX Runtime executes, with the same input names, input types (int64), output
// name and 8-bit operators as the published model, but its weights are a lookup
// table made up here. It proves the wiring, never the quality of a search.

const varint = (value) => {
  const out = [];
  let v = BigInt(value);
  do {
    let byte = Number(v & 0x7fn);
    v >>= 7n;
    if (v > 0n) byte |= 0x80;
    out.push(byte);
  } while (v > 0n);
  return Buffer.from(out);
};
const int = (field, value) => Buffer.concat([varint(field << 3), varint(value)]);
const bytes = (field, value) => {
  const body = Buffer.isBuffer(value) ? value : Buffer.from(value);
  return Buffer.concat([varint((field << 3) | 2), varint(body.length), body]);
};
const message = (...parts) => Buffer.concat(parts);

const FLOAT = 1, UINT8 = 2, INT8 = 3, INT64 = 7;

const tensor = (name, type, dims, typed) => message(
  ...dims.map((d) => int(1, d)),
  int(2, type),
  bytes(8, name),
  bytes(9, Buffer.from(typed.buffer, typed.byteOffset, typed.byteLength)),
);
const valueInfo = (name, type, dims) => message(
  bytes(1, name),
  bytes(2, bytes(1, message(
    int(1, type),
    bytes(2, message(...dims.map((d) => bytes(1, typeof d === 'number' ? int(1, d) : bytes(2, d))))),
  ))),
);
const node = (op, inputs, outputs, attributes = []) => message(
  ...inputs.map((i) => bytes(1, i)),
  ...outputs.map((o) => bytes(2, o)),
  bytes(4, op),
  ...attributes.map(([name, value]) => bytes(5, message(bytes(1, name), int(3, value), int(20, 2)))),
);

/** Deterministic pseudo-random rows, so two different tokens are nearly orthogonal. */
export function embeddingTable(rows, hidden) {
  const table = new Float32Array(rows * hidden);
  let state = 0x2545f491;
  for (let i = 0; i < table.length; i++) {
    state ^= state << 13; state ^= state >>> 17; state ^= state << 5;
    table[i] = ((state >>> 0) / 0xffffffff) * 2 - 1;
  }
  return table;
}

/**
 * last_hidden_state = quantized-identity(table[input_ids] + segment[token_type_ids]) * attention_mask
 */
export function syntheticMiniLmOnnx({ vocabSize, hidden = 384 }) {
  const segment = new Float32Array(2 * hidden);
  segment.fill(1000, hidden); // Any non-zero token_type_id is impossible to miss.
  const identity = new Int8Array(hidden * hidden);
  for (let i = 0; i < hidden; i++) identity[i * hidden + i] = 1;

  const graph = message(
    bytes(1, node('Gather', ['table', 'input_ids'], ['words'])),
    bytes(1, node('Gather', ['segment', 'token_type_ids'], ['segments'])),
    bytes(1, node('Add', ['words', 'segments'], ['x'])),
    bytes(1, node('DynamicQuantizeLinear', ['x'], ['x_q', 'x_scale', 'x_zero'])),
    bytes(1, node('MatMulInteger', ['x_q', 'identity', 'x_zero', 'w_zero'], ['y_int'])),
    bytes(1, node('Cast', ['y_int'], ['y_float'], [['to', FLOAT]])),
    bytes(1, node('Mul', ['y_float', 'x_scale'], ['y'])),
    bytes(1, node('Cast', ['attention_mask'], ['mask'], [['to', FLOAT]])),
    bytes(1, node('Unsqueeze', ['mask', 'last_axis'], ['mask3'])),
    bytes(1, node('Mul', ['y', 'mask3'], ['last_hidden_state'])),
    bytes(2, 'synthetic-minilm'),
    bytes(5, tensor('table', FLOAT, [vocabSize, hidden], embeddingTable(vocabSize, hidden))),
    bytes(5, tensor('segment', FLOAT, [2, hidden], segment)),
    bytes(5, tensor('identity', INT8, [hidden, hidden], identity)),
    bytes(5, tensor('w_zero', INT8, [], new Int8Array([0]))),
    bytes(5, tensor('last_axis', INT64, [1], new BigInt64Array([2n]))),
    ...['input_ids', 'attention_mask', 'token_type_ids'].map((name) =>
      bytes(11, valueInfo(name, INT64, ['batch_size', 'sequence_length']))),
    bytes(12, valueInfo('last_hidden_state', FLOAT, ['batch_size', 'sequence_length', hidden])),
  );
  const model = message(
    int(1, 8), bytes(2, 'edgeinfer-synthetic-fixture'), bytes(7, graph), bytes(8, message(bytes(1, ''), int(2, 13))),
  );
  return model.buffer.slice(model.byteOffset, model.byteOffset + model.byteLength);
}

/**
 * tokenizer.json with the structure all-MiniLM-L6-v2 ships: a full
 * BertNormalizer (strip_accents null), BertPreTokenizer and WordPiece.
 * The vocabulary holds only what the caller passes in.
 */
export function miniLmTokenizerJson(vocab) {
  const special = { '[PAD]': 0, '[UNK]': 100, '[CLS]': 101, '[SEP]': 102, '[MASK]': 103 };
  return {
    version: '1.0',
    truncation: { direction: 'Right', max_length: 128, strategy: 'LongestFirst', stride: 0 },
    padding: null,
    added_tokens: Object.entries(special).map(([content, id]) => ({
      id, content, single_word: false, lstrip: false, rstrip: false, normalized: false, special: true,
    })),
    normalizer: {
      type: 'BertNormalizer', clean_text: true, handle_chinese_chars: true, strip_accents: null, lowercase: true,
    },
    pre_tokenizer: { type: 'BertPreTokenizer' },
    decoder: { type: 'WordPiece', prefix: '##', cleanup: true },
    model: {
      type: 'WordPiece', unk_token: '[UNK]', continuing_subword_prefix: '##', max_input_chars_per_word: 100,
      vocab: { ...special, ...vocab },
    },
  };
}

/** Every lower-cased word and symbol in the given texts, as whole-word vocabulary entries. */
export function vocabularyFor(texts, firstId = 104) {
  const words = new Set();
  for (const text of texts) {
    for (const piece of text.toLowerCase().normalize('NFD').replace(/\p{Mn}/gu, '').match(/[\p{L}\p{N}]+|[^\s\p{L}\p{N}]/gu) ?? []) {
      words.add(piece);
    }
  }
  return Object.fromEntries([...words].map((word, i) => [word, firstId + i]));
}
