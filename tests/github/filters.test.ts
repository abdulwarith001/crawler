import { describe, it, expect } from 'vitest';
import { DirectoryFilter } from '../../src/plugins/github/filters/directoryFilter.js';
import { ExtensionFilter } from '../../src/plugins/github/filters/extensionFilter.js';
import { SizeFilter } from '../../src/plugins/github/filters/sizeFilter.js';
import { LanguageDetector } from '../../src/plugins/github/filters/languageDetector.js';
import { CompositeFileFilter } from '../../src/plugins/github/filters/compositeFilter.js';
import { CollectorConfigLoader } from '../../src/plugins/github/config/configLoader.js';

describe('DirectoryFilter', () => {
  const filter = new DirectoryFilter(['node_modules', 'vendor', 'dist', '.git']);

  it('should reject paths in ignored directories', () => {
    expect(filter.shouldKeep({ path: 'node_modules/express/index.js' }).allowed).toBe(false);
    expect(filter.shouldKeep({ path: 'src/vendor/lib.js' }).allowed).toBe(false);
    expect(filter.shouldKeep({ path: '.git/config' }).allowed).toBe(false);
  });

  it('should allow clean source code paths', () => {
    expect(filter.shouldKeep({ path: 'src/components/button.tsx' }).allowed).toBe(true);
    expect(filter.shouldKeep({ path: 'lib/utils.py' }).allowed).toBe(true);
  });
});

describe('ExtensionFilter', () => {
  const filter = new ExtensionFilter(['png', 'pdf', 'zip', 'exe', 'min.js']);

  it('should reject files with ignored extensions', () => {
    expect(filter.shouldKeep({ path: 'assets/logo.png' }).allowed).toBe(false);
    expect(filter.shouldKeep({ path: 'docs/manual.pdf' }).allowed).toBe(false);
    expect(filter.shouldKeep({ path: 'dist/bundle.min.js' }).allowed).toBe(false);
  });

  it('should allow allowed code extensions', () => {
    expect(filter.shouldKeep({ path: 'src/main.ts' }).allowed).toBe(true);
    expect(filter.shouldKeep({ path: 'index.js' }).allowed).toBe(true);
  });
});

describe('SizeFilter', () => {
  const filter = new SizeFilter(2 * 1024 * 1024); // 2 MB

  it('should reject files larger than max size', () => {
    expect(filter.shouldKeep({ path: 'large_dataset.json', sizeBytes: 3 * 1024 * 1024 }).allowed).toBe(false);
  });

  it('should allow files under max size', () => {
    expect(filter.shouldKeep({ path: 'small.ts', sizeBytes: 500 * 1024 }).allowed).toBe(true);
  });
});

describe('LanguageDetector', () => {
  const detector = new LanguageDetector();

  it('should detect languages based on file extensions', () => {
    expect(detector.detectLanguage('src/app.ts')).toBe('TypeScript');
    expect(detector.detectLanguage('main.go')).toBe('Go');
    expect(detector.detectLanguage('lib.rs')).toBe('Rust');
    expect(detector.detectLanguage('script.py')).toBe('Python');
    expect(detector.detectLanguage('queries.sql')).toBe('SQL');
  });

  it('should return Unknown for unrecognized extensions', () => {
    expect(detector.detectLanguage('data.xyz123')).toBe('Unknown');
  });
});

describe('CompositeFileFilter', () => {
  const config = new CollectorConfigLoader().load();
  const composite = new CompositeFileFilter(config);

  it('should filter out unwanted files and record statistics', () => {
    composite.resetStats();

    expect(composite.shouldKeep({ path: 'src/index.ts', sizeBytes: 1000 }).allowed).toBe(true);
    expect(composite.shouldKeep({ path: 'node_modules/react/index.js' }).allowed).toBe(false);
    expect(composite.shouldKeep({ path: 'assets/image.png' }).allowed).toBe(false);

    const stats = composite.getStats();
    expect(stats.acceptedCount).toBe(1);
    expect(stats.skippedCount).toBe(2);
  });
});
