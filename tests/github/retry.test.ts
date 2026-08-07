import { describe, it, expect } from 'vitest';
import { withRetry } from '../../src/plugins/github/utils/retry.js';

describe('withRetry', () => {
  it('should return value on first success', async () => {
    const result = await withRetry(
      async () => 42,
      { maxAttempts: 3, baseDelayMs: 10 }
    );
    expect(result).toBe(42);
  });

  it('should retry on failure and eventually succeed', async () => {
    let attempts = 0;
    const result = await withRetry(
      async () => {
        attempts++;
        if (attempts < 3) throw new Error('transient');
        return 'success';
      },
      { maxAttempts: 3, baseDelayMs: 10 }
    );
    expect(result).toBe('success');
    expect(attempts).toBe(3);
  });

  it('should throw after exhausting all attempts', async () => {
    await expect(
      withRetry(
        async () => { throw new Error('permanent'); },
        { maxAttempts: 2, baseDelayMs: 10 }
      )
    ).rejects.toThrow('permanent');
  });

  it('should respect isRetryable predicate', async () => {
    let attempts = 0;
    await expect(
      withRetry(
        async () => {
          attempts++;
          throw new Error('non-retryable');
        },
        {
          maxAttempts: 3,
          baseDelayMs: 10,
          isRetryable: () => false,
        }
      )
    ).rejects.toThrow('non-retryable');
    expect(attempts).toBe(1); // Should not retry
  });

  it('should apply exponential backoff delays', async () => {
    const start = Date.now();
    let attempts = 0;
    try {
      await withRetry(
        async () => {
          attempts++;
          throw new Error('fail');
        },
        { maxAttempts: 3, baseDelayMs: 50 }
      );
    } catch {
      // expected
    }
    const elapsed = Date.now() - start;
    expect(attempts).toBe(3);
    // Should wait at least 50ms (first backoff) + 100ms (second backoff) = 150ms
    expect(elapsed).toBeGreaterThanOrEqual(100);
  });
});
