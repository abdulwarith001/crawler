import pLimit, { LimitFunction } from 'p-limit';

export interface SchedulerOptions {
  concurrency: number;
}

/**
 * Scheduler responsibility:
 * Manages async worker task execution, enforcing strict global concurrency bounds via p-limit.
 */
export class Scheduler {
  private limiter: LimitFunction;
  private concurrency: number;

  constructor(options: SchedulerOptions) {
    this.concurrency = Math.max(1, options.concurrency);
    this.limiter = pLimit(this.concurrency);
  }

  /**
   * Schedules an asynchronous worker task within the concurrency pool.
   *
   * @param task Function returning a Promise
   */
  schedule<T>(task: () => Promise<T>): Promise<T> {
    return this.limiter(task);
  }

  /**
   * Returns the current number of tasks currently executing.
   */
  get activeCount(): number {
    return this.limiter.activeCount;
  }

  /**
   * Returns the number of tasks waiting for an available concurrency slot.
   */
  get pendingCount(): number {
    return this.limiter.pendingCount;
  }

  /**
   * Returns configured max concurrency limit.
   */
  get maxConcurrency(): number {
    return this.concurrency;
  }

  /**
   * Clears pending queued tasks in the scheduler pool.
   */
  clearQueue(): void {
    this.limiter.clearQueue();
  }
}
