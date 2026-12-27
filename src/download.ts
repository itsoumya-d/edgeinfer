// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2026 Soumya Debnath

/** One progress report for one file. `loaded` counts bytes after any content decoding. */
export interface DownloadProgress {
  url: string;
  loaded: number;
  /** From Content-Length. Undefined when the server does not send a usable one. */
  total?: number;
  /** True when the bytes came from the Cache API and nothing was downloaded. */
  fromCache: boolean;
  /** True on the last report for this file. */
  done: boolean;
}

/** Per-transfer options; covers response headers and the entire response body. */
export interface DownloadOptions {
  signal?: AbortSignal;
  /** Default 120 seconds per model/tokenizer transfer, not an inference timeout. */
  downloadTimeoutMs?: number;
  /** Called while a file downloads, and once with `fromCache: true` on a cache hit. */
  onProgress?: (progress: DownloadProgress) => void;
}

/** Read a response body completely, reporting bytes as they arrive. */
export async function readBody(
  response: Response,
  url: string,
  onProgress?: (progress: DownloadProgress) => void
): Promise<ArrayBuffer> {
  if (!onProgress) return response.arrayBuffer();
  if (!response.body) {
    const buffer = await response.arrayBuffer();
    onProgress({ url, loaded: buffer.byteLength, total: buffer.byteLength, fromCache: false, done: true });
    return buffer;
  }

  const declared = Number(response.headers.get('content-length'));
  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  // Content-Length is the compressed size when the server used gzip or brotli,
  // while `loaded` counts decoded bytes. Stop quoting a total that is overtaken.
  const total = () => (declared > 0 && loaded <= declared ? declared : undefined);
  onProgress({ url, loaded, total: total(), fromCache: false, done: false });
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    onProgress({ url, loaded, total: total(), fromCache: false, done: false });
  }

  const bytes = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  onProgress({ url, loaded, total: loaded, fromCache: false, done: true });
  return bytes.buffer;
}

/** Compatible with AbortController implementations without throwIfAborted. */
export function checkDownloadAbort(signal?: AbortSignal): void {
  if (signal?.aborted) throw signal.reason ?? new DOMException('Download aborted', 'AbortError');
}

export async function withDownloadDeadline<T>(operation: (signal: AbortSignal) => Promise<T>, options: DownloadOptions = {}): Promise<T> {
  const timeout = options.downloadTimeoutMs ?? 120000;
  if (!Number.isFinite(timeout) || timeout <= 0 || timeout > 2147483647) {
    throw new RangeError('downloadTimeoutMs must be between 0 and 2147483647 milliseconds');
  }
  const controller = new AbortController();
  const abort = () => controller.abort(options.signal?.reason);
  if (options.signal?.aborted) abort();
  else options.signal?.addEventListener('abort', abort, { once: true });
  const timer = setTimeout(() => controller.abort(new DOMException('Download deadline exceeded', 'TimeoutError')), timeout);
  let onAbort: () => void = () => {};
  try {
    checkDownloadAbort(controller.signal);
    const cancelled = new Promise<never>((_, reject) => {
      onAbort = () => reject(controller.signal.reason ?? new DOMException('Download aborted', 'AbortError'));
      controller.signal.addEventListener('abort', onAbort, { once: true });
    });
    return await Promise.race([operation(controller.signal), cancelled]);
  } finally {
    clearTimeout(timer);
    controller.signal.removeEventListener('abort', onAbort);
    options.signal?.removeEventListener('abort', abort);
  }
}
