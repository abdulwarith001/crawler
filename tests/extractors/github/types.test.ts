import { describe, it, expect } from 'vitest';
import {
  FileTypeSchema,
  ExtractedFileSchema,
  RepoMetadataSchema,
  RepoStatisticsSchema,
  ExtractedRepoDatasetSchema,
} from '../../../src/extractors/github/types/index.js';

describe('GitHub Extractor Domain Types & Zod Schemas', () => {
  it('should validate FileType enum values correctly', () => {
    expect(FileTypeSchema.parse('source')).toBe('source');
    expect(FileTypeSchema.parse('test')).toBe('test');
    expect(FileTypeSchema.parse('configuration')).toBe('configuration');
    expect(() => FileTypeSchema.parse('invalid')).toThrow();
  });

  it('should validate an ExtractedFile record with raw unmodified content', () => {
    const fileData = {
      path: 'src/index.ts',
      language: 'TypeScript',
      extension: '.ts',
      type: 'source',
      size: 1024,
      content: 'console.log("hello world");',
    };

    const parsed = ExtractedFileSchema.parse(fileData);
    expect(parsed.path).toBe('src/index.ts');
    expect(parsed.language).toBe('TypeScript');
    expect(parsed.content).toBe('console.log("hello world");');
  });

  it('should validate complete ExtractedRepoDataset container schema', () => {
    const datasetData = {
      repository: {
        name: 'facebook/react',
        owner: 'facebook',
        repo: 'react',
        url: 'https://github.com/facebook/react',
        primaryLanguage: 'TypeScript',
        languages: ['TypeScript', 'JavaScript'],
        license: 'MIT',
        framework: 'React',
        packageManager: 'npm',
        buildTool: 'vite',
        testFramework: 'vitest',
        projectType: 'library',
      },
      statistics: {
        totalFiles: 1,
        sourceFiles: 1,
        testFiles: 0,
        configFiles: 0,
        docFiles: 0,
        exampleFiles: 0,
        scriptFiles: 0,
        assetFiles: 0,
        generatedFiles: 0,
        binaryFiles: 0,
        unknownFiles: 0,
        totalSizeBytes: 1024,
      },
      files: [
        {
          path: 'src/index.ts',
          language: 'TypeScript',
          extension: '.ts',
          type: 'source',
          size: 1024,
          content: 'export default {};',
        },
      ],
      extractedAt: '2026-08-06T12:00:00.000Z',
    };

    const parsed = ExtractedRepoDatasetSchema.parse(datasetData);
    expect(parsed.repository.name).toBe('facebook/react');
    expect(parsed.statistics.sourceFiles).toBe(1);
    expect(parsed.files[0].path).toBe('src/index.ts');
  });
});
