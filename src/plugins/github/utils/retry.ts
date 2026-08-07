/**
 * Generic retry utility with exponential backoff.
 * Shared by GitCloneDownloader, GitHubClient, and other modules.
 */

export interface RetryOptions {
  /** Maximum number of attempts (including the first). */
  maxAttempts: number;
  /** Base delay in ms before the first retry. Each subsequent retry doubles. */
  baseDelayMs: number;
  /** Optional label for log messages. */
  label?: string;
  /** Optional predicate to decide if the error is retryable. Defaults to always retryable. */
  isRetryable?: (err: unknown) => boolean;
}

/**
 * Executes `fn` up to `maxAttempts` times with exponential backoff on failure.
 *
 * @param fn Async function to execute
 * @param options Retry configuration
 * @returns The resolved value of `fn`
 * @throws The last error if all attempts are exhausted
 */
export async function withRetry<T>(
  fn: () => Promise<T>,
  options: RetryOptions
): Promise<T> {
  const { maxAttempts, baseDelayMs, label, isRetryable } = options;
  let lastError: unknown;

  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    try {
      return await fn();
    } catch (err) {
      lastError = err;

      if (isRetryable && !isRetryable(err)) {
        throw err;
      }

      if (attempt < maxAttempts) {
        const delayMs = baseDelayMs * Math.pow(2, attempt - 1);
        if (label) {
          console.warn(
            `[Retry] ${label} failed (attempt ${attempt}/${maxAttempts}), retrying in ${delayMs}ms...`
          );
        }
        await new Promise((resolve) => setTimeout(resolve, delayMs));
      }
    }
  }

  throw lastError;
}
