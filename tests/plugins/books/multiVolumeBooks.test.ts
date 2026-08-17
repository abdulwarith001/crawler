import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import { BookExtractor } from '../../../src/extractors/books/bookExtractor.js';
import { BooksConfigSchema, type BookSourceMetadata } from '../../../src/plugins/books/types/index.js';

describe('Multi-Volume Book Pipeline Tests', () => {
  const testRawDir = 'tests/fixtures/raw_multivolume';
  const testExtractedDir = 'tests/fixtures/extracted_multivolume';

  beforeEach(async () => {
    await fs.mkdir(testRawDir, { recursive: true });
    await fs.mkdir(testExtractedDir, { recursive: true });
  });

  afterEach(async () => {
    await fs.rm(testRawDir, { recursive: true, force: true }).catch(() => {});
    await fs.rm(testExtractedDir, { recursive: true, force: true }).catch(() => {});
  });

  it('should validate MultiVolumeBookEntry in BooksConfigSchema', () => {
    const config = {
      remoteLinks: [
        'https://example.com/single.pdf',
        {
          title: 'The Decline and Fall of the Roman Empire',
          author: 'Edward Gibbon',
          volumes: [
            'https://example.com/vol1.txt',
            { volume: 2, title: 'Volume II', url: 'https://example.com/vol2.txt' },
          ],
        },
      ],
      localSources: [],
    };

    const parsed = BooksConfigSchema.parse(config);
    expect(parsed.remoteLinks).toHaveLength(2);
    expect(typeof parsed.remoteLinks[0]).toBe('string');
    expect(typeof parsed.remoteLinks[1]).toBe('object');
  });

  it('should extract and merge multi-volume books into a single unified book document', async () => {
    const bundleId = 'bundle_test_123';
    const masterTitle = 'Complete History of Rome';

    // Vol 1 raw file and meta
    const vol1Text = 'Chapter 1: The Founding of the City.\nRomulus founded Rome on the Palatine Hill.';
    const vol1Path = path.join(testRawDir, 'vol1.txt');
    const vol1MetaPath = path.join(testRawDir, 'vol1.txt.meta.json');
    const vol1Meta: BookSourceMetadata = {
      sourceType: 'remote',
      sourceUrl: 'https://example.com/vol1.txt',
      retrievedAt: new Date().toISOString(),
      rawSha256: 'abc1',
      fileSizeBytes: vol1Text.length,
      format: 'txt',
      originalFileName: 'vol1.txt',
      bundleInfo: {
        bundleId,
        masterTitle,
        author: 'Theodor Mommsen',
        volumeIndex: 1,
        volumeLabel: 'Volume I',
        totalVolumes: 2,
      },
    };

    // Vol 2 raw file and meta
    const vol2Text = 'Chapter 1: The Punic Wars.\nRome fought Carthage for Mediterranean dominance.';
    const vol2Path = path.join(testRawDir, 'vol2.txt');
    const vol2MetaPath = path.join(testRawDir, 'vol2.txt.meta.json');
    const vol2Meta: BookSourceMetadata = {
      sourceType: 'remote',
      sourceUrl: 'https://example.com/vol2.txt',
      retrievedAt: new Date().toISOString(),
      rawSha256: 'abc2',
      fileSizeBytes: vol2Text.length,
      format: 'txt',
      originalFileName: 'vol2.txt',
      bundleInfo: {
        bundleId,
        masterTitle,
        author: 'Theodor Mommsen',
        volumeIndex: 2,
        volumeLabel: 'Volume II',
        totalVolumes: 2,
      },
    };

    await fs.writeFile(vol1Path, vol1Text);
    await fs.writeFile(vol1MetaPath, JSON.stringify(vol1Meta));
    await fs.writeFile(vol2Path, vol2Text);
    await fs.writeFile(vol2MetaPath, JSON.stringify(vol2Meta));

    const extractor = new BookExtractor(testRawDir, testExtractedDir);
    const summary = await extractor.extractAll(() => {});

    expect(summary.successful).toBe(1);
    expect(summary.outputFiles).toHaveLength(1);

    const extractedRaw = await fs.readFile(summary.outputFiles[0], 'utf-8');
    const extractedBook = JSON.parse(extractedRaw);

    expect(extractedBook.metadata.title).toBe(masterTitle);
    expect(extractedBook.metadata.author).toBe('Theodor Mommsen');
    expect(extractedBook.chapters).toHaveLength(2);
    expect(extractedBook.chapters[0].title).toContain('Volume I');
    expect(extractedBook.chapters[1].title).toContain('Volume II');
    expect(extractedBook.fullText).toContain('--- VOLUME I ---');
    expect(extractedBook.fullText).toContain('--- VOLUME II ---');
    expect(extractedBook.fullText).toContain('Romulus founded Rome');
    expect(extractedBook.fullText).toContain('Rome fought Carthage');
  });
});
