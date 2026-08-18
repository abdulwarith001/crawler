/**
 * Universal Node.js Global Polyfills.
 * Ensures Node 18/20 compatibility for undici, fetch, and DOM utilities.
 */

if (typeof globalThis.File === 'undefined') {
  try {
    if (typeof globalThis.Blob !== 'undefined') {
      class FilePolyfill extends (globalThis.Blob as any) {
        name: string;
        lastModified: number;
        constructor(chunks: any[] = [], name = 'file', options: any = {}) {
          super(chunks, options);
          this.name = name;
          this.lastModified = options?.lastModified || Date.now();
        }
      }
      (globalThis as any).File = FilePolyfill;
    } else {
      class DummyFile {
        name: string;
        lastModified: number;
        constructor(_chunks: any[] = [], name = 'file', options: any = {}) {
          this.name = name;
          this.lastModified = options?.lastModified || Date.now();
        }
      }
      (globalThis as any).File = DummyFile;
    }
  } catch {
    // Ignore polyfill fallback errors
  }
}
