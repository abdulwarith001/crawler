import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import { RemoteBookFetcher } from './fetcher/remoteBookFetcher.js';
import { LocalBookImporter } from './importer/localBookImporter.js';
import { BooksConfigSchema, type BooksConfig } from './types/index.js';

export interface BooksCollectionSummary {
  remoteSuccessCount: number;
  remoteFailedCount: number;
  localSuccessCount: number;
  localFailedCount: number;
  totalRawFiles: number;
  totalBytes: number;
}

export class BooksCollector {
  private config: BooksConfig;

  constructor(config: BooksConfig) {
    this.config = config;
  }

  static async fromConfigFile(configPath?: string): Promise<BooksCollector> {
    const candidate = configPath || 'config/json/books.json';
    const candidatePaths = [
      candidate,
      candidate.includes('config/json/') ? candidate.replace('config/json/', 'config/') : candidate.replace('config/', 'config/json/'),
    ];

    let raw: string | null = null;
    for (const p of candidatePaths) {
      try {
        raw = await fs.readFile(p, 'utf-8');
        break;
      } catch {
        // try next
      }
    }

    if (raw === null) {
      raw = await fs.readFile(candidate, 'utf-8');
    }
    const parsed = JSON.parse(raw);
    const validated = BooksConfigSchema.parse(parsed);
    return new BooksCollector(validated);
  }

  async run(log: (msg: string) => void = console.log): Promise<BooksCollectionSummary> {
    log('\n========================================');
    log('  Starting Books Ingestion Pipeline');
    log('========================================');
    log(`  Remote Links to fetch : ${this.config.remoteLinks.length}`);
    log(`  Local Source patterns : ${this.config.localSources.length}`);
    log(`  Output Directory      : "${this.config.outputDir}"`);
    log('========================================\n');

    await fs.mkdir(this.config.outputDir, { recursive: true });

    // 1. Fetch Remote Books
    const remoteFetcher = new RemoteBookFetcher(this.config);
    const remoteResults = await remoteFetcher.fetchAll(log);

    // 2. Ingest Local Books
    const localImporter = new LocalBookImporter(this.config);
    const localResults = await localImporter.importAll(log);

    const remoteSuccess = remoteResults.filter((r) => r.success);
    const remoteFailed = remoteResults.filter((r) => !r.success);
    const localSuccess = localResults.filter((r) => r.success);
    const localFailed = localResults.filter((r) => !r.success);

    const totalBytes =
      remoteSuccess.reduce((acc, r) => acc + (r.metadata?.fileSizeBytes || 0), 0) +
      localSuccess.reduce((acc, r) => acc + (r.metadata?.fileSizeBytes || 0), 0);

    const summary: BooksCollectionSummary = {
      remoteSuccessCount: remoteSuccess.length,
      remoteFailedCount: remoteFailed.length,
      localSuccessCount: localSuccess.length,
      localFailedCount: localFailed.length,
      totalRawFiles: remoteSuccess.length + localSuccess.length,
      totalBytes,
    };

    log('\n========================================');
    log('  Books Collection Summary');
    log('========================================');
    log(`  Remote Ingested : ${summary.remoteSuccessCount} (Failed: ${summary.remoteFailedCount})`);
    log(`  Local Ingested  : ${summary.localSuccessCount} (Failed: ${summary.localFailedCount})`);
    log(`  Total Raw Files : ${summary.totalRawFiles}`);
    log(`  Total Raw Size  : ${(summary.totalBytes / (1024 * 1024)).toFixed(2)} MB`);
    log('========================================\n');

    return summary;
  }
}
