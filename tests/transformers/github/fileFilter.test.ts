import { describe, it, expect } from 'vitest';
import { FileFilter } from '../../../src/transformers/github/filter/fileFilter.js';

describe('FileFilter Subsystem', () => {
  const filter = new FileFilter();

  it('should include clean source and documentation files', () => {
    const validFile = {
      path: 'src/index.ts',
      category: 'source',
      language: 'TypeScript',
      code: 'export const hello = "world";',
      size: 30,
    };

    expect(filter.shouldIncludeFile(validFile)).toBe(true);
  });

  it('should exclude binary, generated, and vendored files correctly', () => {
    const binaryFile = {
      path: 'assets/logo.png',
      category: 'binary',
      code: 'BINARY',
    };

    const lockfile = {
      path: 'package-lock.json',
      category: 'generated',
      code: '{ "name": "lock" }',
    };

    const vendoredFile = {
      path: 'node_modules/express/index.js',
      category: 'source',
      code: 'module.exports = {};',
    };

    const emptyFile = {
      path: 'empty.ts',
      category: 'source',
      code: '   \n  ',
    };

    expect(filter.shouldIncludeFile(binaryFile)).toBe(false);
    expect(filter.shouldIncludeFile(lockfile)).toBe(false);
    expect(filter.shouldIncludeFile(vendoredFile)).toBe(false);
    expect(filter.shouldIncludeFile(emptyFile)).toBe(false);
  });
});
