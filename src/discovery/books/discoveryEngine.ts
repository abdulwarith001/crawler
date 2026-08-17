import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import pLimit from 'p-limit';
import { GenericHtmlAdapter } from './adapters/genericHtmlAdapter.js';
import { GutendexAdapter } from './adapters/gutendexAdapter.js';
import { LibreTextsAdapter } from './adapters/libretextsAdapter.js';
import { OpenStaxAdapter } from './adapters/openstaxAdapter.js';
import { StandardEbooksAdapter } from './adapters/standardEbooksAdapter.js';
import { DiscoveryCacheManager } from './cache/discoveryCache.js';
import { DiscoveryDeduplicator } from './deduplicator/discoveryDeduplicator.js';
import { MetadataExtractor } from './extractor/metadataExtractor.js';
import { TopicTagResolver } from './resolver/tagResolver.js';
import {
  type BookSourceAdapter,
  type DiscoveredBook,
  type DiscoveryConfig,
  type DiscoverySummary,
  type RawBookCandidate,
} from './types.js';
import { UrlValidator } from './validator/urlValidator.js';

export class DiscoveryEngine {
  private config: DiscoveryConfig;
  private adapters: BookSourceAdapter[] = [];
  private validator: UrlValidator;
  private deduplicator: DiscoveryDeduplicator;
  private cache: DiscoveryCacheManager;

  constructor(config: DiscoveryConfig, cacheDir: string = '.cache/discovered') {
    this.config = config;
    this.validator = new UrlValidator(config);
    this.deduplicator = new DiscoveryDeduplicator();
    this.cache = new DiscoveryCacheManager(cacheDir);

    // Register specialized adapters first, GenericHtmlAdapter as final fallback
    this.adapters = [
      new GutendexAdapter(),
      new OpenStaxAdapter(),
      new LibreTextsAdapter(),
      new StandardEbooksAdapter(),
      new GenericHtmlAdapter(),
    ];
  }

  registerAdapter(adapter: BookSourceAdapter): void {
    this.adapters.unshift(adapter); // Custom adapters registered by user get highest priority
  }

  async clearCache(): Promise<void> {
    await this.cache.clear();
  }

  async run(log: (msg: string) => void = console.log): Promise<DiscoverySummary> {
    // 0. Expand tags/topics into actionable provider URLs
    const combinedTags = [...(this.config.tags || []), ...(this.config.topics || [])];
    if (combinedTags.length > 0) {
      const resolvedFromTags = TopicTagResolver.resolveTagsToUrls(combinedTags, this.config.providers);
      const existingSources = new Set(this.config.sources);
      for (const url of resolvedFromTags) {
        if (!existingSources.has(url)) {
          this.config.sources.push(url);
          existingSources.add(url);
        }
      }
      log(`[DISCOVERY] 🏷️ Resolved ${combinedTags.length} tag(s) into ${resolvedFromTags.length} source endpoint(s): [${combinedTags.join(', ')}]`);
    }

    // Prioritize instant API endpoints (Gutendex, OpenStax, StandardEbooks) first!
    this.config.sources.sort((a, b) => {
      const aIsApi = a.includes('gutendex.com') || a.includes('openstax.org') || a.includes('standardebooks.org');
      const bIsApi = b.includes('gutendex.com') || b.includes('openstax.org') || b.includes('standardebooks.org');
      if (aIsApi && !bIsApi) return -1;
      if (!aIsApi && bIsApi) return 1;
      return 0;
    });

    log('\n========================================');
    log('  Starting Book Discovery Engine');
    log('========================================');
    log(`  Sources to crawl      : ${this.config.sources.length}`);
    log(`  Max Pages per source  : ${this.config.maxPages}`);
    log(`  Max Crawl Depth       : ${this.config.maxDepth}`);
    log(`  Output Destination    : "${this.config.outputFile}"`);
    log('========================================\n');

    // 0. Initialize Discovery Cache
    const cacheStats = await this.cache.init();
    if (cacheStats.visitedCount > 0 || cacheStats.candidateCount > 0) {
      log(`[DISCOVERY] 💾 Resumed from cache (.cache/discovered): ${cacheStats.visitedCount} page(s) visited, ${cacheStats.candidateCount} candidate(s) cached.`);
    }

    // 1. Load existing book configuration for duplicate filtering
    const existingCount = await this.deduplicator.loadExistingConfig(this.config.existingBooksConfigPath);
    log(`[DISCOVERY] Loaded ${existingCount} existing book reference(s) for deduplication.`);

    const allDiscoveredCandidates: RawBookCandidate[] = [];

    // 2. Discover candidates across all supplied sources
    for (const sourceUrl of this.config.sources) {
      const adapter = this.findAdapter(sourceUrl);
      log(`[DISCOVERY] 🔌 Using adapter [${adapter.name}] for: ${sourceUrl}`);
      const candidates = await adapter.discover(sourceUrl, this.config, log, this.cache);
      allDiscoveredCandidates.push(...candidates);
    }

    // Also include any cached candidates
    const cachedCandidates = this.cache.getCandidates();
    const candidateUrls = new Set(allDiscoveredCandidates.map((c) => c.url));
    for (const cached of cachedCandidates) {
      if (!candidateUrls.has(cached.url)) {
        allDiscoveredCandidates.push(cached);
        candidateUrls.add(cached.url);
      }
    }

    log(`\n[DISCOVERY] Total candidate books discovered: ${allDiscoveredCandidates.length}`);
    log(`[DISCOVERY] 🔍 Validating candidate links in parallel (Concurrency: ${this.config.concurrency})...\n`);

    // 3. Pipelined Streaming Validation & Live Token Tracker
    const limit = pLimit(this.config.concurrency);
    const validBooksList: DiscoveredBook[] = [];
    const outputDir = path.dirname(this.config.outputFile);
    await fs.mkdir(outputDir, { recursive: true });

    let totalEstimatedTokens = 0;
    const targetTokens = 250_000_000;
    let validatedCount = 0;

    const validationTasks = allDiscoveredCandidates.map((candidate) =>
      limit(async () => {
        const val = await this.validator.validate(candidate);
        if (val.valid && val.canonicalUrl && val.format) {
          const finalTitle = candidate.contextTitle || MetadataExtractor.titleFromUrl(val.canonicalUrl);
          const book: DiscoveredBook = {
            title: MetadataExtractor.cleanTitle(finalTitle),
            author: candidate.author,
            url: val.canonicalUrl,
            format: val.format,
            source: candidate.sourceUrl,
            sourceDomain: candidate.sourceDomain,
            category: candidate.category,
            license: candidate.license,
            fileSizeBytes: val.fileSizeBytes,
            contentType: val.contentType,
            discoveredAt: new Date().toISOString(),
          };

          // Estimate token yield based on file size (avg ~4 bytes/char, ~4 chars/token)
          const estTokens = Math.max(50_000, Math.round((val.fileSizeBytes || 500_000) * 0.25));
          totalEstimatedTokens += estTokens;

          validBooksList.push(book);
          await this.cache.addValidatedBook(book);
          validatedCount++;

          if (validatedCount % 10 === 0 || validatedCount === allDiscoveredCandidates.length) {
            const pct = ((totalEstimatedTokens / targetTokens) * 100).toFixed(1);
            const barLength = 20;
            const filled = Math.min(barLength, Math.round((totalEstimatedTokens / targetTokens) * barLength));
            const bar = '█'.repeat(filled) + '░'.repeat(barLength - filled);

            log(`[DISCOVERY] 🎯 Progress: [${bar}] ${(totalEstimatedTokens / 1_000_000).toFixed(1)}M / 250M Tokens (${pct}%) | ${validBooksList.length} verified books`);
            // Stream partial output to disk
            await fs.writeFile(this.config.outputFile, JSON.stringify(validBooksList, null, 2), 'utf-8');
          }
        }
      })
    );

    await Promise.all(validationTasks);
    await this.cache.saveValidatedBooks();
    log(`\n[DISCOVERY] Total Valid books: ${validBooksList.length}`);

    // 4. Deduplicate against existing configuration and intra-run candidates
    const { newBooks, duplicateCount } = this.deduplicator.filterUniqueBooks(validBooksList);

    log(`[DISCOVERY] Existing catalog duplicates skipped: ${duplicateCount}`);
    log(`[DISCOVERY] New verified books: ${newBooks.length}`);

    // 5. Final write of discovered new books to output
    await fs.writeFile(this.config.outputFile, JSON.stringify(newBooks, null, 2), 'utf-8');

    log(`\n[DISCOVERY] ✅ Wrote ${newBooks.length} new discovered book(s) to "${this.config.outputFile}"\n`);

    log(`\n[DISCOVERY] ✅ Wrote ${newBooks.length} new discovered book(s) to "${this.config.outputFile}"\n`);

    return {
      totalSources: this.config.sources.length,
      pagesCrawled: 0, // Recorded in adapter
      linksFound: 0,
      candidatesFound: allDiscoveredCandidates.length,
      validBooks: validBooksList.length,
      existingDuplicates: duplicateCount,
      newBooks: newBooks.length,
      outputFile: this.config.outputFile,
      discoveredBooks: newBooks,
    };
  }

  private findAdapter(sourceUrl: string): BookSourceAdapter {
    for (const adapter of this.adapters) {
      if (adapter.canHandle(sourceUrl)) {
        return adapter;
      }
    }
    return this.adapters[this.adapters.length - 1]; // Fallback to GenericHtmlAdapter
  }
}
