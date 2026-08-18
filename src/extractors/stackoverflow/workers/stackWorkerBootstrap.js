import { register } from 'node:module';
import { workerData } from 'node:worker_threads';

if (typeof globalThis.File === 'undefined') {
  class NodeFile extends Blob {
    constructor(sources, name, options = {}) {
      super(sources, options);
      this.name = name;
      this.lastModified = options.lastModified || Date.now();
    }
  }
  globalThis.File = NodeFile;
}

if (workerData?.workerPath) {
  try {
    register('tsx', import.meta.url);
  } catch {
    // Fallback if tsx loader is already active
  }
  import(workerData.workerPath);
}
