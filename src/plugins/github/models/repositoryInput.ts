import { RepositoryRef, RepositoryRefSchema } from '../types/index.js';

/**
 * Custom Error for Invalid Repository Input format.
 */
export class InvalidRepositoryInputError extends Error {
  constructor(message: string) {
    super(`[RepositoryInputParser] ${message}`);
    this.name = 'InvalidRepositoryInputError';
  }
}

/**
 * RepositoryInputParser Responsibility:
 * Parse, normalize, and validate heterogeneous inputs into strongly-typed `RepositoryRef` objects.
 * Supports:
 * - `"owner/repo"` strings
 * - `"https://github.com/owner/repo"` URLs
 * - `{ owner: "...", repo: "..." }` objects
 * - JSON string inputs
 */
export class RepositoryInputParser {
  /**
   * Parses raw input data into a clean, deduplicated array of RepositoryRef value objects.
   *
   * @param input Raw input (string JSON, array of strings, or array of objects)
   * @returns Array of validated RepositoryRef objects
   */
  public parse(input: unknown): RepositoryRef[] {
    let rawArray: unknown[] = [];

    if (typeof input === 'string') {
      const trimmed = input.trim();
      if (trimmed.startsWith('[') || trimmed.startsWith('{')) {
        try {
          const parsed = JSON.parse(trimmed);
          rawArray = Array.isArray(parsed) ? parsed : [parsed];
        } catch {
          throw new InvalidRepositoryInputError(`Failed to parse JSON input string: "${input}"`);
        }
      } else {
        rawArray = [trimmed];
      }
    } else if (Array.isArray(input)) {
      rawArray = input;
    } else if (typeof input === 'object' && input !== null) {
      rawArray = [input];
    } else {
      throw new InvalidRepositoryInputError('Input must be a string, JSON string, object, or array');
    }

    if (rawArray.length === 0) {
      throw new InvalidRepositoryInputError('Repository list cannot be empty');
    }

    const results: RepositoryRef[] = [];
    const seen = new Set<string>();

    for (let i = 0; i < rawArray.length; i++) {
      const item = rawArray[i];
      const ref = this.parseSingleItem(item, i);
      const key = `${ref.owner.toLowerCase()}/${ref.repo.toLowerCase()}`;

      if (!seen.has(key)) {
        seen.add(key);
        results.push(ref);
      }
    }

    return results;
  }

  /**
   * Parses a single item (string or object) into a RepositoryRef.
   */
  private parseSingleItem(item: unknown, index: number): RepositoryRef {
    let owner = '';
    let repo = '';

    if (typeof item === 'string') {
      const parsed = this.parseStringRepo(item.trim());
      owner = parsed.owner;
      repo = parsed.repo;
    } else if (typeof item === 'object' && item !== null) {
      const obj = item as Record<string, unknown>;
      owner = String(obj.owner || obj.organization || '').trim();
      repo = String(obj.repo || obj.name || obj.repository || '').trim();
    } else {
      throw new InvalidRepositoryInputError(`Item at index ${index} is not a valid repository string or object`);
    }

    const validationResult = RepositoryRefSchema.safeParse({ owner, repo });
    if (!validationResult.success) {
      const issue = validationResult.error.issues[0]?.message || 'Invalid owner/repo format';
      throw new InvalidRepositoryInputError(`Invalid repository at index ${index}: ${issue}`);
    }

    return validationResult.data;
  }

  /**
   * Parses string formats like "owner/repo" or "https://github.com/owner/repo"
   */
  private parseStringRepo(rawStr: string): { owner: string; repo: string } {
    if (rawStr.startsWith('http://') || rawStr.startsWith('https://')) {
      try {
        const url = new URL(rawStr);
        const parts = url.pathname.split('/').filter(Boolean);
        if (parts.length >= 2) {
          const owner = parts[0];
          let repo = parts[1];
          if (repo.endsWith('.git')) {
            repo = repo.slice(0, -4);
          }
          return { owner, repo };
        }
      } catch {
        // Fall through to standard split
      }
    }

    const parts = rawStr.split('/').filter(Boolean);
    if (parts.length === 2) {
      let repo = parts[1];
      if (repo.endsWith('.git')) {
        repo = repo.slice(0, -4);
      }
      return { owner: parts[0], repo };
    }

    throw new InvalidRepositoryInputError(`String "${rawStr}" is not a valid "owner/repo" or GitHub URL`);
  }
}
