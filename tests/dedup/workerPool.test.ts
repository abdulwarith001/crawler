import { describe, it, expect } from 'vitest';
import { DedupWorkerPool } from '../../src/dedup/workers/dedupWorkerPool.js';

describe('DedupWorkerPool Subsystem', () => {
  it('should process batch tasks and calculate signatures', async () => {
    const pool = new DedupWorkerPool(2);
    const tasks = [
      { id: '1', text: 'Hello World' },
      { id: '2', text: 'Testing worker pool concurrency' },
    ];

    const results = await pool.processBatch(tasks);
    expect(results.size).toBe(2);
    expect(results.get('1')?.exactHash).toBeDefined();
    expect(results.get('2')?.exactHash).toBeDefined();
  });
});
