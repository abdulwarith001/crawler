import '../../../utils/polyfill.js';
import { register } from 'node:module';
import { workerData } from 'node:worker_threads';

if (workerData?.workerPath) {
  try {
    register('tsx', import.meta.url);
  } catch {
    // Fallback if tsx loader is already active
  }
  import(workerData.workerPath);
}
