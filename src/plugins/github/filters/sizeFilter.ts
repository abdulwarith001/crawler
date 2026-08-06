import { FileFilter, FileFilterItem, FilterResult } from './interfaces.js';

/**
 * SizeFilter Responsibility:
 * Rejects files exceeding the configurable maximum byte threshold.
 */
export class SizeFilter implements FileFilter {
  readonly name = 'SizeFilter';

  constructor(private readonly maxFileSizeBytes: number) {}

  shouldKeep(item: FileFilterItem): FilterResult {
    if (item.sizeBytes !== undefined && item.sizeBytes > this.maxFileSizeBytes) {
      const sizeMB = (item.sizeBytes / (1024 * 1024)).toFixed(2);
      const maxMB = (this.maxFileSizeBytes / (1024 * 1024)).toFixed(2);
      return {
        allowed: false,
        reason: `File size (${sizeMB} MB) exceeds maximum allowed size (${maxMB} MB)`,
      };
    }

    return { allowed: true };
  }
}
