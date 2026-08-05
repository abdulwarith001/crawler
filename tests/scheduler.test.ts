import { describe, it, expect } from 'vitest';
import { Scheduler } from '../src/crawler/scheduler.js';

describe('Scheduler', () => {
  it('should enforce concurrency limits', async () => {
    const concurrency = 2;
    const scheduler = new Scheduler({ concurrency });

    let activeRunning = 0;
    let maxObservedActive = 0;

    const createTask = (id: number, delayMs: number) => {
      return scheduler.schedule(async () => {
        activeRunning++;
        maxObservedActive = Math.max(maxObservedActive, activeRunning);
        await new Promise((resolve) => setTimeout(resolve, delayMs));
        activeRunning--;
        return id;
      });
    };

    const tasks = [
      createTask(1, 50),
      createTask(2, 50),
      createTask(3, 50),
      createTask(4, 50),
    ];

    const results = await Promise.all(tasks);

    expect(results).toEqual([1, 2, 3, 4]);
    expect(maxObservedActive).toBeLessThanOrEqual(concurrency);
  });
});
