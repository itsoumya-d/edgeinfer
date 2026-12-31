// Runs the original `repairInferenceOutput` of this repo and writes fixtures/repair_inference_output.json.
// The Rust core in rust/repair_inference_output must give the same answer for every case.
import { mkdirSync, writeFileSync } from "node:fs";
import * as original from "../src/verify-repair.ts";

const repairInferenceOutput = original.repairInferenceOutput ?? original.default?.repairInferenceOutput;

// Each case: ["short_name", [first argument, second argument, ...]].
const CASES = [
  [
    "clean_classify_passes",
    [{ id: "c1", kind: "classify", model: "mobilenet-v3", provider: "webgpu", latencyMs: 12, output: [{ label: "cat", score: 0.7 }, { label: "dog", score: 0.3 }] }],
  ],
  [
    "clean_detect_passes",
    [{ id: "d1", kind: "detect", model: "yolo-tiny", provider: "wasm", latencyMs: 25, imageWidth: 640, imageHeight: 480, output: [{ label: "person", score: 0.91, bbox: [10, 20, 200, 300] }] }],
  ],
  [
    "clean_generate_passes",
    [{ id: "g1", kind: "generate", model: "tinyllama", provider: "cpu", latencyMs: 40, output: { text: "Hello world", tokenIds: [101, 202, 303] } }],
  ],
  [
    "repair_classify_full",
    [{ id: "c2", kind: "classify", model: "  resnet\u0000  ", provider: "  WebGPU ", output: [{ label: " dog ", score: "0.2" }, { label: "\tcat\u0007", score: 1.02 }] }],
  ],
  [
    "repair_detect_bbox_swap_clamp",
    [{ id: "d2", kind: "detect", model: "ssd", provider: "WASM", latencyMs: "18", imageWidth: 100, imageHeight: 80, output: [{ label: "car", score: "0.85", bbox: ["120", "90", "-5", "10"] }] }],
  ],
  [
    "repair_generate_dirty_text_and_tokens",
    [{ id: "g2", kind: "generate", model: "qwen-mini", latencyMs: "55", output: { text: "  ok\u0001\n ", tokenIds: ["7", "42", 99] } }],
  ],
  [
    "empty_model_and_label",
    [{ id: "e1", kind: "classify", model: "   ", provider: "wasm", latencyMs: 5, output: [{ label: "  ", score: 1 }] }],
  ],
  [
    "empty_classify_output",
    [{ id: "e2", kind: "classify", model: "vit", provider: "cpu", latencyMs: 3, output: [] }],
  ],
  [
    "zero_score_sum_classify",
    [{ id: "z1", kind: "classify", model: "vit", provider: "wasm", latencyMs: 4, output: [{ label: "a", score: 0 }, { label: "b", score: -0.02 }] }],
  ],
  [
    "limit_max_rounds_capped",
    [{ id: "l1", kind: "classify", model: " bert ", output: [{ label: "a", score: 0.4 }, { label: "b", score: 0.4 }] }, undefined, 10],
  ],
  [
    "negative_latency_and_token",
    [{ id: "n1", kind: "generate", model: "gpt2", provider: "cpu", latencyMs: -5, output: { text: "hi", tokenIds: [1, -2] } }],
  ],
  [
    "unicode_labels_and_text",
    [{ id: "u1", kind: "generate", model: " café\u0008 ", provider: "wasm", latencyMs: 9, output: { text: "  日本語 🔐\u0000 ", tokenIds: [10, 20] } }],
  ],
  [
    "duplicate_classify_labels",
    [{ id: "dup1", kind: "classify", model: "clip", provider: "webgpu", latencyMs: 7, output: [{ label: "bird", score: 0.3 }, { label: "bird", score: 0.3 }] }],
  ],
  [
    "invalid_kind_and_degenerate_bbox",
    [{ id: "inv1", kind: "detect", model: "yolo", provider: "wasm", latencyMs: 6, imageWidth: 100, imageHeight: 100, output: [{ label: "box", score: 0.5, bbox: [10, 20, 10, 50] }] }],
  ],
  [
    "invalid_unknown_kind",
    [{ id: "inv2", kind: "segment", model: "sam", provider: "badprov", latencyMs: "oops", output: null }],
  ],
];

// Calls the original function with the arguments of one case.
function call(args) {
  return repairInferenceOutput(...args);
}

const cases = CASES.map(([name, args]) => {
  const given = JSON.parse(JSON.stringify(args));
  try {
    return { name, args: given, expected: call(args) ?? null };
  } catch (error) {
    return { name, args: given, error: error.name };
  }
});
const data = { unit: "repair_inference_output", source: "src/verify-repair.ts:repairInferenceOutput", cases };
mkdirSync(new URL("../fixtures/", import.meta.url), { recursive: true });
writeFileSync(new URL("../fixtures/repair_inference_output.json", import.meta.url), JSON.stringify(data, null, 2) + "\n");
process.stdout.write(`${cases.length} cases written to fixtures/repair_inference_output.json\n`);
