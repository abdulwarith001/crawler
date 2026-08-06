import { FileFilter, FileFilterItem, FilterResult } from './interfaces.js';

/**
 * DirectoryFilter Responsibility:
 * Rejects files residing within any configured ignored directory path segment.
 */
export class DirectoryFilter implements FileFilter {
  readonly name = 'DirectoryFilter';
  private readonly ignoredSet: Set<string>;

  constructor(ignoredDirectories: string[]) {
    this.ignoredSet = new Set(ignoredDirectories.map((dir) => dir.toLowerCase()));
  }

  shouldKeep(item: FileFilterItem): FilterResult {
    const segments = item.path.split('/').map((s) => s.toLowerCase());

    for (const segment of segments) {
      if (this.ignoredSet.has(segment)) {
        return {
          allowed: false,
          reason: `Ignored directory segment: "${segment}"`,
        };
      }
    }

    return { allowed: true };
  }
}
