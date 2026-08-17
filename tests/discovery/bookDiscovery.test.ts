import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import { DiscoveryConfigSchema, type DiscoveredBook, type RawBookCandidate } from '../../src/discovery/books/types.js';
import { MetadataExtractor } from '../../src/discovery/books/extractor/metadataExtractor.js';
import { DiscoveryDeduplicator } from '../../src/discovery/books/deduplicator/discoveryDeduplicator.js';
import { UrlValidator } from '../../src/discovery/books/validator/urlValidator.js';
import { GenericHtmlAdapter } from '../../src/discovery/books/adapters/genericHtmlAdapter.js';
import { DiscoveryEngine } from '../../src/discovery/books/discoveryEngine.js';

describe('Book Discovery Subsystem Tests', () => {
  const testOutputDir = 'tests/fixtures/discovery_output';
  const testOutputFile = path.join(testOutputDir, 'discovered.json');
  const testConfigPath = path.join(testOutputDir, 'books_config.json');

  beforeEach(async () => {
    await fs.mkdir(testOutputDir, { recursive: true });
  });

  afterEach(async () => {
    await fs.rm(testOutputDir, { recursive: true, force: true }).catch(() => {});
  });

  // -------------------------------------------------------------------------
  // 1. DiscoveryConfigSchema Tests
  // -------------------------------------------------------------------------
  describe('DiscoveryConfigSchema', () => {
    it('should validate valid configuration with defaults', () => {
      const parsed = DiscoveryConfigSchema.parse({
        sources: ['https://example.edu/open-textbooks/'],
      });

      expect(parsed.sources).toEqual(['https://example.edu/open-textbooks/']);
      expect(parsed.maxDepth).toBe(3);
      expect(parsed.maxPages).toBe(100);
      expect(parsed.maxBooks).toBe(500);
      expect(parsed.requestDelayMs).toBe(500);
      expect(parsed.concurrency).toBe(4);
      expect(parsed.outputFile).toBe('output/discovered/books.json');
    });

    it('should accept configuration with tags and default sources', () => {
      const parsed = DiscoveryConfigSchema.parse({
        tags: ['computer-science', 'physics'],
      });
      expect(parsed.tags).toEqual(['computer-science', 'physics']);
      expect(parsed.sources).toEqual([]);
    });

    it('should reject invalid URL strings in sources', () => {
      expect(() => DiscoveryConfigSchema.parse({ sources: ['not-a-url'] })).toThrow();
    });
  });

  // -------------------------------------------------------------------------
  // 2. MetadataExtractor Tests
  // -------------------------------------------------------------------------
  describe('MetadataExtractor', () => {
    it('should clean raw title strings from download buttons and noise', () => {
      expect(MetadataExtractor.cleanTitle('Linear Algebra (PDF Download)')).toBe('Linear Algebra');
      expect(MetadataExtractor.cleanTitle('01 - Introduction to Physics.pdf')).toBe('Introduction to Physics');
      expect(MetadataExtractor.cleanTitle('Calculus [Full Text Free Download]')).toBe('Calculus');
      expect(MetadataExtractor.cleanTitle('Think Python 2e.epub')).toBe('Think Python 2e');
    });

    it('should extract title from URL path as fallback', () => {
      expect(MetadataExtractor.titleFromUrl('https://example.edu/books/differential-equations.pdf')).toBe('differential equations');
      expect(MetadataExtractor.titleFromUrl('https://site.org/downloads/quantum_mechanics_vol1.epub')).toBe('quantum mechanics vol1');
    });

    it('should extract structured metadata from HTML tags', () => {
      const html = `
        <!DOCTYPE html>
        <html>
          <head>
            <meta name="citation_title" content="Principles of Biochemistry">
            <meta name="citation_author" content="Jane Doe, John Smith">
            <link rel="license" href="https://creativecommons.org/licenses/by/4.0/">
          </head>
          <body>
            <nav class="breadcrumb">
              <a href="/">Home</a>
              <a href="/biology">Biological Sciences</a>
              <a href="/biochem">Biochemistry</a>
            </nav>
            <h1>Principles of Biochemistry</h1>
            <p class="byline">by Jane Doe and John Smith</p>
          </body>
        </html>
      `;

      const meta = MetadataExtractor.extractFromHtml(html, 'https://example.edu/book/123');
      expect(meta.title).toBe('Principles of Biochemistry');
      expect(meta.author).toBe('Jane Doe, John Smith');
      expect(meta.category).toBe('Biological Sciences > Biochemistry');
      expect(meta.license).toBe('CC BY 4.0');
    });
  });

  // -------------------------------------------------------------------------
  // 3. DiscoveryDeduplicator Tests
  // -------------------------------------------------------------------------
  describe('DiscoveryDeduplicator', () => {
    it('should normalize URLs by removing tracking params and trailing slashes', () => {
      const dedup = new DiscoveryDeduplicator();
      const url1 = 'https://EXAMPLE.EDU/book.pdf?utm_source=twitter&utm_medium=social#chapter1';
      const url2 = 'https://example.edu/book.pdf';

      expect(dedup.normalizeUrl(url1)).toBe(dedup.normalizeUrl(url2));
    });

    it('should load existing configuration and filter duplicates', async () => {
      const dummyConfig = {
        remoteLinks: [
          'https://example.edu/existing-linear-algebra.pdf',
          {
            title: 'Multi-Volume History',
            volumes: ['https://example.edu/history-vol1.txt'],
          },
        ],
      };

      await fs.writeFile(testConfigPath, JSON.stringify(dummyConfig));

      const dedup = new DiscoveryDeduplicator();
      const loaded = await dedup.loadExistingConfig(testConfigPath);
      expect(loaded).toBe(2);

      const candidates: DiscoveredBook[] = [
        {
          title: 'Existing Linear Algebra',
          url: 'https://example.edu/existing-linear-algebra.pdf?utm_source=web',
          format: 'pdf',
          source: 'https://example.edu/catalog',
          sourceDomain: 'example.edu',
          discoveredAt: new Date().toISOString(),
        },
        {
          title: 'Existing History Vol 1',
          url: 'https://example.edu/history-vol1.txt',
          format: 'txt',
          source: 'https://example.edu/catalog',
          sourceDomain: 'example.edu',
          discoveredAt: new Date().toISOString(),
        },
        {
          title: 'Brand New Abstract Algebra',
          url: 'https://example.edu/new-abstract-algebra.pdf',
          format: 'pdf',
          source: 'https://example.edu/catalog',
          sourceDomain: 'example.edu',
          discoveredAt: new Date().toISOString(),
        },
      ];

      const { newBooks, duplicateCount } = dedup.filterUniqueBooks(candidates);
      expect(duplicateCount).toBe(2);
      expect(newBooks).toHaveLength(1);
      expect(newBooks[0].title).toBe('Brand New Abstract Algebra');
    });
  });

  // -------------------------------------------------------------------------
  // 4. UrlValidator Tests
  // -------------------------------------------------------------------------
  describe('UrlValidator', () => {
    it('should reject non-book files based on extensions', async () => {
      const config = DiscoveryConfigSchema.parse({
        sources: ['https://example.edu/'],
      });
      const validator = new UrlValidator(config);

      const candidate: RawBookCandidate = {
        url: 'https://example.edu/logo.png',
        sourceUrl: 'https://example.edu/',
        sourceDomain: 'example.edu',
      };

      const result = await validator.validate(candidate);
      expect(result.valid).toBe(false);
      expect(result.rejectReason).toContain('Non-book');
    });
  });

  // -------------------------------------------------------------------------
  // 5. GenericHtmlAdapter & DiscoveryEngine Tests
  // -------------------------------------------------------------------------
  describe('GenericHtmlAdapter', () => {
    it('should instantiate and accept any source URL as fallback', () => {
      const adapter = new GenericHtmlAdapter();
      expect(adapter.name).toBe('GenericHtmlAdapter');
      expect(adapter.canHandle('https://open.umn.edu/opentextbooks')).toBe(true);
    });
  });

  describe('DiscoveryEngine End-to-End Flow', () => {
    it('should initialize DiscoveryEngine and process sources with mock adapter', async () => {
      const config = DiscoveryConfigSchema.parse({
        sources: ['https://example.edu/open-textbooks/'],
        outputFile: testOutputFile,
        existingBooksConfigPath: testConfigPath,
        concurrency: 2,
      });

      const testCacheDir = path.join(testOutputDir, '.cache_test_engine');
      const engine = new DiscoveryEngine(config, testCacheDir);

      // Register a mock custom adapter for deterministic testing
      const mockAdapter = {
        name: 'MockTestAdapter',
        canHandle: (url: string) => url.includes('example.edu'),
        discover: async (sourceUrl: string) => {
          return [
            {
              url: 'https://example.edu/book1.pdf',
              sourceUrl,
              sourceDomain: 'example.edu',
              contextTitle: 'Calculus Volume 1',
              author: 'Dr. Euler',
              formatHint: 'pdf' as const,
            },
            {
              url: 'https://example.edu/book2.epub',
              sourceUrl,
              sourceDomain: 'example.edu',
              contextTitle: 'Modern Physics',
              author: 'Dr. Planck',
              formatHint: 'epub' as const,
            },
          ];
        },
      };

      engine.registerAdapter(mockAdapter);

      // Mock validator validate method
      vi.spyOn(UrlValidator.prototype, 'validate').mockImplementation(async (c) => {
        return {
          valid: true,
          canonicalUrl: c.url,
          format: c.formatHint || 'pdf',
          fileSizeBytes: 500000,
          contentType: c.formatHint === 'epub' ? 'application/epub+zip' : 'application/pdf',
        };
      });

      const summary = await engine.run(() => {});

      expect(summary.totalSources).toBe(1);
      expect(summary.candidatesFound).toBe(2);
      expect(summary.validBooks).toBe(2);
      expect(summary.newBooks).toBe(2);

      const savedJson = JSON.parse(await fs.readFile(testOutputFile, 'utf-8'));
      expect(savedJson).toHaveLength(2);
      expect(savedJson[0].title).toBe('Calculus Volume 1');
      expect(savedJson[0].author).toBe('Dr. Euler');
      expect(savedJson[0].url).toBe('https://example.edu/book1.pdf');
      expect(savedJson[0].format).toBe('pdf');
      expect(savedJson[1].title).toBe('Modern Physics');
      expect(savedJson[1].author).toBe('Dr. Planck');
      expect(savedJson[1].url).toBe('https://example.edu/book2.epub');
      expect(savedJson[1].format).toBe('epub');
    });
  });

  // -------------------------------------------------------------------------
  // 7. DiscoveryCacheManager Tests
  // -------------------------------------------------------------------------
  describe('DiscoveryCacheManager', () => {
    it('should persist and reload visited pages and candidates', async () => {
      const testCacheDir = path.join(testOutputDir, '.cache_test');
      const { DiscoveryCacheManager } = await import('../../src/discovery/books/cache/discoveryCache.js');
      const cache = new DiscoveryCacheManager(testCacheDir);

      await cache.init();
      await cache.recordVisitedPage('https://example.edu/page1');
      await cache.saveVisitedPages();

      await cache.addCandidate({
        url: 'https://example.edu/book1.pdf',
        sourceUrl: 'https://example.edu',
        sourceDomain: 'example.edu',
        contextTitle: 'Book 1',
      });
      await cache.saveCandidates();

      // Create new instance pointing to same cache directory
      const cache2 = new DiscoveryCacheManager(testCacheDir);
      const stats = await cache2.init();

      expect(stats.visitedCount).toBe(1);
      expect(stats.candidateCount).toBe(1);
      expect(cache2.isPageVisited('https://example.edu/page1')).toBe(true);
      expect(cache2.isPageVisited('https://example.edu/unvisited')).toBe(false);
      expect(cache2.getCandidates()).toHaveLength(1);
      expect(cache2.getCandidates()[0].url).toBe('https://example.edu/book1.pdf');
    });
  });

  // -------------------------------------------------------------------------
  // 8. TopicTagResolver Tests
  // -------------------------------------------------------------------------
  describe('TopicTagResolver', () => {
    it('should expand subject tags into platform API endpoints', async () => {
      const { TopicTagResolver } = await import('../../src/discovery/books/resolver/tagResolver.js');
      const urls = TopicTagResolver.resolveTagsToUrls(['computer-science', 'mathematics'], ['all']);

      expect(urls.length).toBeGreaterThan(0);
      expect(urls.some((u) => u.includes('gutendex.com'))).toBe(true);
      expect(urls.some((u) => u.includes('openstax.org'))).toBe(true);
      expect(urls.some((u) => u.includes('libretexts.org'))).toBe(true);
      expect(urls.some((u) => u.includes('standardebooks.org'))).toBe(true);
    });
  });
});
