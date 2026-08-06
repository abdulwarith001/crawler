import { FileFilter, FileFilterItem, FilterResult } from './interfaces.js';

/**
 * ExtensionFilter Responsibility:
 * Rejects files matching configured ignored extensions or minified file patterns (e.g. .min.js).
 */
export class ExtensionFilter implements FileFilter {
  readonly name = 'ExtensionFilter';
  private readonly ignoredSet: Set<string>;

  constructor(ignoredExtensions: string[]) {
    this.ignoredSet = new Set(ignoredExtensions.map((ext) => ext.toLowerCase().replace(/^\./, '')));
  }

  shouldKeep(item: FileFilterItem): FilterResult {
    const lowerPath = item.path.toLowerCase();

    // Check compound minified extensions (e.g. min.js, min.css)
    if (lowerPath.endsWith('.min.js') && this.ignoredSet.has('min.js')) {
      return { allowed: false, reason: 'Ignored minified file extension: ".min.js"' };
    }
    if (lowerPath.endsWith('.min.css') && this.ignoredSet.has('min.css')) {
      return { allowed: false, reason: 'Ignored minified file extension: ".min.css"' };
    }

    const lastDotIndex = lowerPath.lastIndexOf('.');
    if (lastDotIndex === -1 || lastDotIndex === lowerPath.length - 1) {
      // No extension
      return { allowed: true };
    }

    const ext = lowerPath.slice(lastDotIndex + 1);
    if (this.ignoredSet.has(ext)) {
      return {
        allowed: false,
        reason: `Ignored file extension: ".${ext}"`,
      };
    }

    return { allowed: true };
  }
}
