import { describe, it, expect } from 'vitest';
import { GlobFilter } from '../../src/plugins/github/filters/globFilter.js';

describe('GlobFilter', () => {
  it('should reject files matching a simple wildcard glob', () => {
    const filter = new GlobFilter(['*.log']);

    expect(filter.shouldKeep({ path: 'debug.log' }).allowed).toBe(false);
    expect(filter.shouldKeep({ path: 'logs/error.log' }).allowed).toBe(false);
    expect(filter.shouldKeep({ path: 'src/index.ts' }).allowed).toBe(true);
  });

  it('should reject files matching double-star glob patterns', () => {
    const filter = new GlobFilter(['**/test/**']);

    expect(filter.shouldKeep({ path: 'src/test/unit.ts' }).allowed).toBe(false);
    expect(filter.shouldKeep({ path: 'test/helpers.js' }).allowed).toBe(false);
    expect(filter.shouldKeep({ path: 'src/index.ts' }).allowed).toBe(true);
  });

  it('should reject files matching directory-level globs', () => {
    const filter = new GlobFilter(['build/*']);

    expect(filter.shouldKeep({ path: 'build/output.js' }).allowed).toBe(false);
    expect(filter.shouldKeep({ path: 'src/build.ts' }).allowed).toBe(true);
  });

  it('should allow all files when no globs are configured', () => {
    const filter = new GlobFilter([]);

    expect(filter.shouldKeep({ path: 'anything.txt' }).allowed).toBe(true);
    expect(filter.shouldKeep({ path: 'deep/nested/file.js' }).allowed).toBe(true);
  });

  it('should handle multiple glob patterns', () => {
    const filter = new GlobFilter(['*.min.js', '*.map', 'coverage/**']);

    expect(filter.shouldKeep({ path: 'dist/bundle.min.js' }).allowed).toBe(false);
    expect(filter.shouldKeep({ path: 'dist/bundle.js.map' }).allowed).toBe(false);
    expect(filter.shouldKeep({ path: 'coverage/lcov.info' }).allowed).toBe(false);
    expect(filter.shouldKeep({ path: 'src/main.ts' }).allowed).toBe(true);
  });
});
