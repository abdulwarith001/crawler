import { describe, it, expect } from 'vitest';
import { BinaryFilter } from '../../src/plugins/github/filters/binaryFilter.js';

describe('BinaryFilter', () => {
  it('should reject files with known binary extensions', () => {
    const filter = new BinaryFilter();

    expect(filter.shouldKeep({ path: 'assets/logo.png' }).allowed).toBe(false);
    expect(filter.shouldKeep({ path: 'fonts/custom.woff2' }).allowed).toBe(false);
    expect(filter.shouldKeep({ path: 'archive.zip' }).allowed).toBe(false);
    expect(filter.shouldKeep({ path: 'binary.exe' }).allowed).toBe(false);
    expect(filter.shouldKeep({ path: 'lib.so' }).allowed).toBe(false);
    expect(filter.shouldKeep({ path: 'data.sqlite' }).allowed).toBe(false);
  });

  it('should allow files with non-binary extensions', () => {
    const filter = new BinaryFilter();

    expect(filter.shouldKeep({ path: 'src/index.ts' }).allowed).toBe(true);
    expect(filter.shouldKeep({ path: 'README.md' }).allowed).toBe(true);
    expect(filter.shouldKeep({ path: 'config.json' }).allowed).toBe(true);
    expect(filter.shouldKeep({ path: 'styles.css' }).allowed).toBe(true);
    expect(filter.shouldKeep({ path: 'Makefile' }).allowed).toBe(true);
  });

  it('should allow files without extensions', () => {
    const filter = new BinaryFilter();

    expect(filter.shouldKeep({ path: 'Dockerfile' }).allowed).toBe(true);
    expect(filter.shouldKeep({ path: 'Makefile' }).allowed).toBe(true);
  });
});

describe('BinaryFilter.hasNullBytes', () => {
  it('should detect null bytes in binary content', () => {
    const binaryBuffer = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x00, 0x01, 0x02]);
    expect(BinaryFilter.hasNullBytes(binaryBuffer)).toBe(true);
  });

  it('should not detect null bytes in text content', () => {
    const textBuffer = Buffer.from('Hello, world!\nexport default {};');
    expect(BinaryFilter.hasNullBytes(textBuffer)).toBe(false);
  });

  it('should only check up to checkBytes limit', () => {
    const buffer = Buffer.alloc(100, 0x41); // All 'A'
    buffer[99] = 0x00; // Null byte at position 99
    expect(BinaryFilter.hasNullBytes(buffer, 50)).toBe(false); // Only checks first 50 bytes
    expect(BinaryFilter.hasNullBytes(buffer, 100)).toBe(true); // Checks all 100 bytes
  });
});
