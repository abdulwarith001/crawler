/**
 * FileFilter Subsystem:
 * Evaluates extracted repository files and filters out binary content, generated build outputs,
 * lockfiles, vendored dependencies, and oversized files.
 */
export class FileFilter {
  private readonly ignoredPathPatterns = [
    /node_modules\//i,
    /vendor\//i,
    /third_party\//i,
    /\.next\//i,
    /dist\//i,
    /build\//i,
    /coverage\//i,
  ];

  private readonly ignoredFilenames = new Set([
    'package-lock.json',
    'pnpm-lock.yaml',
    'yarn.lock',
    'composer.lock',
    'Cargo.lock',
    'Gemfile.lock',
  ]);

  private readonly ignoredExtensions = new Set([
    'png',
    'jpg',
    'jpeg',
    'gif',
    'svg',
    'ico',
    'webp',
    'zip',
    'tar',
    'gz',
    '7z',
    'rar',
    'exe',
    'dll',
    'so',
    'dylib',
    'wasm',
    'pdf',
    'mp3',
    'mp4',
    'mov',
    'map',
  ]);

  /**
   * Evaluates extracted repository file and determines if it should be included in the LLM training document.
   *
   * @param file File object from ExtractedRepoDataset
   * @param maxSizeBytes Max size threshold in bytes (default 500,000)
   * @returns boolean
   */
  public shouldIncludeFile(file: any, maxSizeBytes = 500_000): boolean {
    if (!file || !file.path) return false;

    // 1. Reject empty or whitespace-only code
    const content = file.code || file.content || '';
    if (!content || typeof content !== 'string' || content.trim().length === 0) {
      return false;
    }

    // 2. Reject oversized files
    const size = file.size || content.length;
    if (size > maxSizeBytes) return false;

    // 3. Reject binary or generated categories
    const category = file.category || file.type || '';
    if (category === 'binary' || category === 'generated') {
      return false;
    }

    // 4. Reject vendored dependency paths
    const pathStr = file.path.replace(/\\/g, '/');
    for (const pattern of this.ignoredPathPatterns) {
      if (pattern.test(pathStr)) return false;
    }

    // 5. Reject specific lockfiles
    const basename = pathStr.split('/').pop() || '';
    if (this.ignoredFilenames.has(basename)) return false;

    // 6. Reject binary or map extensions
    const ext = basename.split('.').pop()?.toLowerCase() || '';
    if (this.ignoredExtensions.has(ext)) return false;

    return true;
  }
}
