import path from 'node:path';
import { FileType } from '../types/index.js';

/**
 * FileTypeClassifier Subsystem:
 * Classifies repository files into 1 of 10 structural FileType categories:
 * source, test, documentation, configuration, example, script, asset, generated, binary, unknown.
 */
export class FileTypeClassifier {
  private readonly binaryExtensions = new Set([
    '.png', '.jpg', '.jpeg', '.gif', '.ico', '.webp', '.pdf', '.zip', '.tar', '.gz',
    '.7z', '.exe', '.dll', '.so', '.dylib', '.bin', '.wasm', '.woff', '.woff2', '.ttf',
    '.eot', '.mp3', '.mp4', '.mov', '.avi',
  ]);

  private readonly docExtensions = new Set(['.md', '.markdown', '.rst', '.txt', '.adoc']);
  private readonly assetExtensions = new Set(['.svg', '.css', '.scss', '.sass', '.less']);

  /**
   * Classifies a file path into 1 of 10 FileType categories.
   *
   * @param filePath Relative or absolute file path
   * @returns Classified FileType enum value
   */
  public classify(filePath: string): FileType {
    const normalized = filePath.replace(/\\/g, '/').toLowerCase();
    const basename = path.basename(normalized);
    const ext = path.extname(normalized);

    // 1. Binary
    if (this.binaryExtensions.has(ext)) {
      return 'binary';
    }

    // 2. Test
    if (
      normalized.includes('/tests/') ||
      normalized.includes('/__tests__/') ||
      normalized.includes('/spec/') ||
      normalized.startsWith('tests/') ||
      normalized.startsWith('spec/') ||
      basename.includes('.test.') ||
      basename.includes('.spec.') ||
      basename.endsWith('_test.go') ||
      basename.endsWith('_test.py')
    ) {
      return 'test';
    }

    // 3. Example
    if (
      normalized.includes('/examples/') ||
      normalized.includes('/samples/') ||
      normalized.includes('/demo/') ||
      normalized.startsWith('examples/') ||
      normalized.startsWith('samples/') ||
      normalized.startsWith('demo/') ||
      basename.includes('.example.')
    ) {
      return 'example';
    }

    // 4. Script
    if (
      normalized.includes('/scripts/') ||
      normalized.includes('/bin/') ||
      normalized.startsWith('scripts/') ||
      normalized.startsWith('bin/') ||
      ['.sh', '.bash', '.zsh', '.ps1'].includes(ext)
    ) {
      return 'script';
    }

    // 5. Generated
    if (
      normalized.includes('/dist/') ||
      normalized.includes('/build/') ||
      normalized.includes('/out/') ||
      normalized.startsWith('dist/') ||
      normalized.startsWith('build/') ||
      basename.endsWith('.min.js') ||
      basename.endsWith('.min.css') ||
      ['package-lock.json', 'yarn.lock', 'pnpm-lock.yaml', 'cargo.lock'].includes(basename)
    ) {
      return 'generated';
    }

    // 6. Documentation
    if (
      normalized.includes('/docs/') ||
      normalized.startsWith('docs/') ||
      this.docExtensions.has(ext) ||
      ['license', 'contributing', 'changelog', 'code_of_conduct', 'readme'].some((k) =>
        basename.includes(k)
      )
    ) {
      return 'documentation';
    }

    // 7. Configuration
    if (
      ['.json', '.yml', '.yaml', '.toml', '.xml', '.env', '.ini'].includes(ext) ||
      basename.startsWith('.') ||
      basename.includes('.config.') ||
      ['dockerfile', 'makefile', 'cmakelists.txt', 'tsconfig.json', 'package.json'].includes(basename)
    ) {
      return 'configuration';
    }

    // 8. Asset
    if (this.assetExtensions.has(ext)) {
      return 'asset';
    }

    // 9. Source Code
    if (
      [
        '.ts', '.tsx', '.js', '.jsx', '.py', '.rs', '.go', '.java', '.c', '.cpp',
        '.hpp', '.h', '.kt', '.swift', '.cs', '.rb', '.php', '.vue', '.svelte',
      ].includes(ext)
    ) {
      return 'source';
    }

    return 'unknown';
  }
}
