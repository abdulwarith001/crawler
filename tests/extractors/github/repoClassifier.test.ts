import { describe, it, expect } from 'vitest';
import { RepoClassifier } from '../../../src/extractors/github/classification/repoClassifier.js';
import { ExtractedFile } from '../../../src/extractors/github/types/index.js';

describe('RepoClassifier Subsystem', () => {
  const classifier = new RepoClassifier();

  it('should synthesize repository metadata, primary language, license, and tools correctly', () => {
    const mockFiles: ExtractedFile[] = [
      {
        path: 'src/index.ts',
        language: 'TypeScript',
        extension: '.ts',
        type: 'source',
        size: 5000,
        content: 'import React from "react";',
      },
      {
        path: 'src/App.tsx',
        language: 'TypeScript',
        extension: '.tsx',
        type: 'source',
        size: 3000,
        content: 'export const App = () => <div>Hello</div>;',
      },
      {
        path: 'scripts/deploy.sh',
        language: 'Shell',
        extension: '.sh',
        type: 'script',
        size: 200,
        content: '#!/bin/bash',
      },
      {
        path: 'package.json',
        language: 'JSON',
        extension: '.json',
        type: 'configuration',
        size: 500,
        content: JSON.stringify({ dependencies: { react: '^18.0.0' } }),
      },
      {
        path: 'package-lock.json',
        language: 'JSON',
        extension: '.json',
        type: 'generated',
        size: 10000,
        content: '{}',
      },
      {
        path: 'vite.config.ts',
        language: 'TypeScript',
        extension: '.ts',
        type: 'configuration',
        size: 400,
        content: 'export default {}',
      },
      {
        path: 'vitest.config.ts',
        language: 'TypeScript',
        extension: '.ts',
        type: 'configuration',
        size: 300,
        content: 'export default {}',
      },
      {
        path: 'LICENSE',
        language: 'Unknown',
        extension: '',
        type: 'documentation',
        size: 1000,
        content: 'MIT License\nPermission is hereby granted...',
      },
    ];

    const metadata = classifier.classify('facebook', 'react', mockFiles);

    expect(metadata.name).toBe('facebook/react');
    expect(metadata.primaryLanguage).toBe('TypeScript');
    expect(metadata.languages).toEqual(['JSON', 'Shell', 'TypeScript']);
    expect(metadata.license).toBe('MIT');
    expect(metadata.packageManager).toBe('npm');
    expect(metadata.buildTool).toBe('vite');
    expect(metadata.testFramework).toBe('vitest');
    expect(metadata.framework).toBe('React');
    expect(metadata.projectType).toBe('application');
  });
});
