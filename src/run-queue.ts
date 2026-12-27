// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2026 Soumya Debnath

/**
 * ONNX Runtime Web allows one run at a time per WASM module when WebGPU is in
 * use: an overlapping run fails with "Session already started". The module is
 * shared by every session on the page, so runs are queued here and not per model.
 */
let lastRun: Promise<unknown> = Promise.resolve();

export function runExclusive<T>(run: () => Promise<T>): Promise<T> {
  const result = lastRun.then(run, run);
  lastRun = result.catch(() => undefined);
  return result;
}
