import { FileFilter, FileFilterItem, FilterResult } from './interfaces.js';

/**
 * Set of extensions commonly associated with binary file formats.
 * Used as a fast heuristic before any content-level detection.
 */
const BINARY_EXTENSIONS = new Set([
  'png', 'jpg', 'jpeg', 'gif', 'bmp', 'ico', 'webp', 'svg',
  'pdf', 'zip', 'tar', 'gz', 'rar', '7z', 'bz2', 'xz',
  'exe', 'dll', 'so', 'dylib', 'bin', 'obj', 'o', 'a',
  'mp4', 'avi', 'mov', 'mkv', 'flv', 'wmv',
  'mp3', 'wav', 'flac', 'aac', 'ogg', 'wma',
  'ttf', 'woff', 'woff2', 'eot', 'otf',
  'class', 'pyc', 'pyo',
  'db', 'sqlite', 'sqlite3',
  'DS_Store',
]);

/**
 * BinaryFilter Responsibility:
 * Rejects files that are likely binary based on file extension heuristic.
 */
export class BinaryFilter implements FileFilter {
  readonly name = 'BinaryFilter';

  shouldKeep(item: FileFilterItem): FilterResult {
    if (this.isBinaryByExtension(item.path)) {
      return {
        allowed: false,
        reason: 'Binary file detected (by extension)',
      };
    }

    return { allowed: true };
  }

  /**
   * Checks file content buffer for null bytes (binary indicator) using native C++ buffer search.
   */
  public static hasNullBytes(buffer: Buffer, checkBytes: number = 8192): boolean {
    const limit = Math.min(buffer.length, checkBytes);
    return buffer.subarray(0, limit).includes(0);
  }

  private isBinaryByExtension(filePath: string): boolean {
    const lastDot = filePath.lastIndexOf('.');
    if (lastDot === -1 || lastDot === filePath.length - 1) return false;
    const ext = filePath.slice(lastDot + 1).toLowerCase();
    return BINARY_EXTENSIONS.has(ext);
  }
}
