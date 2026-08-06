import { describe, it, expect } from 'vitest';
import { LanguageDetector } from '../../../src/extractors/github/classification/languageDetector.js';

describe('LanguageDetector Subsystem', () => {
  const detector = new LanguageDetector();

  it('should detect languages based on file extensions correctly', () => {
    expect(detector.detectLanguage('src/index.ts')).toBe('TypeScript');
    expect(detector.detectLanguage('components/Button.tsx')).toBe('TypeScript');
    expect(detector.detectLanguage('main.py')).toBe('Python');
    expect(detector.detectLanguage('main.rs')).toBe('Rust');
    expect(detector.detectLanguage('main.go')).toBe('Go');
    expect(detector.detectLanguage('script.sh')).toBe('Shell');
    expect(detector.detectLanguage('README.md')).toBe('Markdown');
    expect(detector.detectLanguage('package.json')).toBe('JSON');
  });

  it('should detect languages for special filenames without extensions', () => {
    expect(detector.detectLanguage('Dockerfile')).toBe('Dockerfile');
    expect(detector.detectLanguage('Makefile')).toBe('Makefile');
    expect(detector.detectLanguage('Jenkinsfile')).toBe('Groovy');
  });

  it('should return Unknown for unrecognized file extensions', () => {
    expect(detector.detectLanguage('data.xyz')).toBe('Unknown');
    expect(detector.detectLanguage('binary.dat')).toBe('Unknown');
  });
});
