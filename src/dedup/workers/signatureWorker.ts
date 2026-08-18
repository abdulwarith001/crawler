import '../../utils/polyfill.js';
import { parentPort } from 'node:worker_threads';
import crypto from 'node:crypto';

if (parentPort) {
  parentPort.on('message', (task: { id: string; text: string }) => {
    try {
      const exactHash = crypto.createHash('sha256').update(task.text).digest('hex');
      const normalizedText = task.text.toLowerCase().replace(/[\s\W_]+/g, ' ').trim();
      const normalizedHash = normalizedText
        ? crypto.createHash('sha256').update(normalizedText).digest('hex')
        : '';

      parentPort?.postMessage({
        id: task.id,
        exactHash,
        normalizedHash,
      });
    } catch {
      parentPort?.postMessage({ id: task.id, exactHash: '', normalizedHash: '' });
    }
  });
}
