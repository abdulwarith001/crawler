import { describe, it, expect } from 'vitest';
import { FileTypeClassifier } from '../../../src/extractors/github/classification/fileTypeClassifier.js';

describe('FileTypeClassifier Subsystem', () => {
  const classifier = new FileTypeClassifier();

  it('should classify source code files correctly', () => {
    expect(classifier.classify('src/index.ts')).toBe('source');
    expect(classifier.classify('components/Button.tsx')).toBe('source');
    expect(classifier.classify('lib/server.py')).toBe('source');
    expect(classifier.classify('main.rs')).toBe('source');
    expect(classifier.classify('app.go')).toBe('source');
  });

  it('should classify test files correctly', () => {
    expect(classifier.classify('tests/app.test.ts')).toBe('test');
    expect(classifier.classify('src/__tests__/utils.ts')).toBe('test');
    expect(classifier.classify('spec/server_spec.rb')).toBe('test');
    expect(classifier.classify('main_test.go')).toBe('test');
  });

  it('should classify documentation files correctly', () => {
    expect(classifier.classify('README.md')).toBe('documentation');
    expect(classifier.classify('docs/guide.md')).toBe('documentation');
    expect(classifier.classify('LICENSE')).toBe('documentation');
    expect(classifier.classify('CHANGELOG.md')).toBe('documentation');
  });

  it('should classify configuration files correctly', () => {
    expect(classifier.classify('tsconfig.json')).toBe('configuration');
    expect(classifier.classify('.eslintrc.json')).toBe('configuration');
    expect(classifier.classify('Dockerfile')).toBe('configuration');
    expect(classifier.classify('vite.config.ts')).toBe('configuration');
  });

  it('should classify examples, scripts, assets, generated, and binary files correctly', () => {
    expect(classifier.classify('examples/demo.ts')).toBe('example');
    expect(classifier.classify('scripts/deploy.sh')).toBe('script');
    expect(classifier.classify('assets/logo.svg')).toBe('asset');
    expect(classifier.classify('dist/index.js')).toBe('generated');
    expect(classifier.classify('package-lock.json')).toBe('generated');
    expect(classifier.classify('logo.png')).toBe('binary');
    expect(classifier.classify('archive.zip')).toBe('binary');
    expect(classifier.classify('file.xyz')).toBe('unknown');
  });
});
