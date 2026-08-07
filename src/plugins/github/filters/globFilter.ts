import { FileFilter, FileFilterItem, FilterResult } from './interfaces.js';

/**
 * GlobFilter Responsibility:
 * Rejects files matching any of the configured exclusion glob patterns.
 * Supports *, **, and ? wildcards.
 */
export class GlobFilter implements FileFilter {
  readonly name = 'GlobFilter';
  private readonly patterns: RegExp[];

  constructor(excludedGlobs: string[]) {
    this.patterns = excludedGlobs.map((glob) => this.globToRegex(glob));
  }

  shouldKeep(item: FileFilterItem): FilterResult {
    const normalizedPath = item.path.replace(/\\/g, '/');

    for (let i = 0; i < this.patterns.length; i++) {
      if (this.patterns[i].test(normalizedPath)) {
        return {
          allowed: false,
          reason: `Matched excluded glob pattern`,
        };
      }
    }

    return { allowed: true };
  }

  /**
   * Converts a glob pattern to a regular expression.
   */
  private globToRegex(glob: string): RegExp {
    let regexStr = glob
      .replace(/\\/g, '/')
      .replace(/[.+^${}()|[\]]/g, '\\$&')  // escape regex special chars (except * and ?)
      .replace(/\*\*/g, '§§')               // placeholder for **
      .replace(/\*/g, '[^/]*')              // * matches within a segment
      .replace(/\?/g, '[^/]')              // ? matches single char
      .replace(/§§\//g, '(.+/)?')          // **/ matches zero or more directories
      .replace(/\/§§/g, '(/.+)?')          // /** matches zero or more trailing segments
      .replace(/§§/g, '.*');               // standalone ** matches anything

    // Anchor the pattern to match the full path
    return new RegExp(`(^|/)${regexStr}($|/)`);
  }
}
