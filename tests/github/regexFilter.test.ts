import { describe, it, expect } from 'vitest';
import { RegexFilter } from '../../src/plugins/github/filters/regexFilter.js';

describe('RegexFilter', () => {
  it('should reject files matching a regex pattern', () => {
    const filter = new RegexFilter(['\\.test\\.ts$']);

    expect(filter.shouldKeep({ path: 'src/app.test.ts' }).allowed).toBe(false);
    expect(filter.shouldKeep({ path: 'src/app.ts' }).allowed).toBe(true);
  });

  it('should handle multiple regex patterns', () => {
    const filter = new RegexFilter(['\\.spec\\.', '__mocks__']);

    expect(filter.shouldKeep({ path: 'src/app.spec.ts' }).allowed).toBe(false);
    expect(filter.shouldKeep({ path: '__mocks__/api.ts' }).allowed).toBe(false);
    expect(filter.shouldKeep({ path: 'src/app.ts' }).allowed).toBe(true);
  });

  it('should allow all files when no patterns are configured', () => {
    const filter = new RegexFilter([]);

    expect(filter.shouldKeep({ path: 'anything.txt' }).allowed).toBe(true);
  });

  it('should gracefully handle invalid regex patterns', () => {
    // Invalid regex should be silently skipped
    const filter = new RegexFilter(['[invalid', '\\.log$']);

    expect(filter.shouldKeep({ path: 'app.log' }).allowed).toBe(false);
    expect(filter.shouldKeep({ path: 'app.ts' }).allowed).toBe(true);
  });

  it('should match against normalized forward-slash paths', () => {
    const filter = new RegexFilter(['src/vendor/']);

    expect(filter.shouldKeep({ path: 'src/vendor/lib.js' }).allowed).toBe(false);
    expect(filter.shouldKeep({ path: 'src/main.ts' }).allowed).toBe(true);
  });
});
