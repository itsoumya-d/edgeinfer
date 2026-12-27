// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2026 Soumya Debnath

import { EventEmitter } from './events';
import { withDownloadDeadline, DownloadOptions, checkDownloadAbort, readBody } from './download';

export class ModelCache extends EventEmitter {
  private cacheName: string;

  constructor(cacheName: string = 'edgeinfer-models') {
    super();
    this.cacheName = cacheName;
  }

  /**
   * Fetch a file, or return it from the Cache API. The cache is an optimisation:
   * when the browser refuses it (private windows, full disk, blocked storage)
   * the download still succeeds and a `cacheError` event is emitted.
   */
  async getModel(url: string, forceDownload: boolean = false, options: DownloadOptions = {}): Promise<ArrayBuffer> {
    return withDownloadDeadline(async signal => {
      let cache: Cache | undefined;
      let cached: Response | undefined;
      try {
        cache = typeof caches === 'undefined' ? undefined : await caches.open(this.cacheName);
        cached = !forceDownload && cache ? await cache.match(url) : undefined;
      } catch (error) {
        cache = undefined;
        this.emit('cacheError', error);
      }
      checkDownloadAbort(signal);
      if (cached) {
        const buffer = await cached.arrayBuffer();
        checkDownloadAbort(signal);
        options.onProgress?.({
          url, loaded: buffer.byteLength, total: buffer.byteLength, fromCache: true, done: true,
        });
        return buffer;
      }
      this.emit('downloadStart', url);
      checkDownloadAbort(signal);
      const response = await fetch(url, { signal });
      if (!response.ok) {
        await response.body?.cancel();
        throw new Error(`EdgeInfer: failed to fetch model from ${url} - HTTP ${response.status} ${response.statusText}`);
      }
      if (response.status === 206 || response.headers.has('content-range')) {
        await response.body?.cancel();
        throw new Error('EdgeInfer: partial model responses are not supported');
      }
      // Read completely before committing, so aborted/truncated bodies cannot be cached.
      const buffer = await readBody(response, url, options.onProgress);
      checkDownloadAbort(signal);
      if (cache) {
        try {
          await cache.put(url, new Response(buffer, { headers: response.headers }));
        } catch (error) {
          this.emit('cacheError', error);
        }
      }
      checkDownloadAbort(signal);
      this.emit('downloadComplete', url);
      return buffer;
    }, options);
  }
}
