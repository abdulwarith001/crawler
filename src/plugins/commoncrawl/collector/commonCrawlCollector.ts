import axios from 'axios';
import zlib from 'zlib';
import readline from 'readline';
import pLimit from 'p-limit';
import type { CommonCrawlConfig } from '../types/index.js';
import { ManifestResolver } from '../client/manifestResolver.js';
import { WarcStreamParser } from '../parser/warcStreamParser.js';
import { BoilerplateCleaner } from '../cleaners/boilerplateCleaner.js';
import { CommonCrawlQualityScorer } from '../scoring/commonCrawlQualityScorer.js';
import { ShardedWriter, IngestionMetrics } from '../storage/shardedWriter.js';

export class CommonCrawlCollector {
  private config: CommonCrawlConfig;
  private manifestResolver: ManifestResolver;
  private scorer: CommonCrawlQualityScorer;
  private writer: ShardedWriter;
  private isTerminated = false;

  constructor(config: CommonCrawlConfig) {
    this.config = config;
    this.manifestResolver = new ManifestResolver(config);
    this.scorer = new CommonCrawlQualityScorer(config.qualityThresholds);
    this.writer = new ShardedWriter(config);
  }

  public async collectAll(
    log: (msg: string) => void = console.log
  ): Promise<IngestionMetrics> {
    log(`[COMMON CRAWL] 🚀 Launching High-Throughput Ingestion Engine...`);
    log(`[COMMON CRAWL] 🎯 Target Tokens: ${this.config.targetTokens.toLocaleString()} | Max WET Files: ${this.config.maxWetFiles} | Concurrency: ${this.config.concurrency} workers`);

    const checkpoint = await this.manifestResolver.loadCheckpoint();
    const pendingUrls = await this.manifestResolver.resolvePendingWetUrls(checkpoint);

    if (pendingUrls.length === 0) {
      log(`[COMMON CRAWL] ⚡ All target WET files already completed in checkpoint.`);
      return this.writer.getMetrics(checkpoint.completedWetFiles.length, this.config.maxWetFiles);
    }

    log(`[COMMON CRAWL] 📦 Discovered ${pendingUrls.length} pending WET segment(s) to process.`);
    await this.writer.init();

    const limit = pLimit(this.config.concurrency);
    let filesProcessedCount = 0;
    let lastReportedTime = Date.now();

    const processSingleWetFile = async (wetUrl: string): Promise<void> => {
      if (this.isTerminated) return;
      const fileName = wetUrl.split('/').pop() || wetUrl;

      try {
        const response = await axios.get(wetUrl, {
          responseType: 'stream',
          headers: { 'User-Agent': 'Mozilla/5.0 (CommonCrawl-LLM-Harvester/1.0)' },
          timeout: this.config.requestTimeoutMs,
        });

        const gunzip = zlib.createGunzip({ chunkSize: 4 * 1024 * 1024 });
        const stream = response.data.pipe(gunzip);
        const rl = readline.createInterface({ input: stream, crlfDelay: Infinity });

        for await (const record of WarcStreamParser.parseRecords(rl)) {
          if (this.isTerminated) {
            response.data.destroy();
            break;
          }

          this.writer.warcRecordsScanned++;

          // 1. Boilerplate cleaning
          const { cleanedText, boilerplateLinesRemoved } = BoilerplateCleaner.clean(record.payload);

          // 2. Continuous Quality Scoring with Soft Signals
          const quality = this.scorer.evaluate(cleanedText, boilerplateLinesRemoved);

          if (!quality.passed) {
            this.writer.docsRejected++;
            continue;
          }

          // 3. Write Document to Shard
          const title = record.targetUri.split('/').pop() || record.targetUri;
          await this.writer.writeDocument(
            record.targetUri,
            title,
            cleanedText,
            quality.qualityScore,
            record.warcDate
          );

          // Check token target termination condition
          if (this.writer.totalTokens >= this.config.targetTokens) {
            log(`\n[COMMON CRAWL] 🎯 TARGET REACHED! ${this.writer.totalTokens.toLocaleString()} tokens collected (Target: ${this.config.targetTokens.toLocaleString()}).`);
            this.isTerminated = true;
            response.data.destroy();
            break;
          }

          // Periodic progress log (every 5 seconds)
          if (Date.now() - lastReportedTime > 5000) {
            lastReportedTime = Date.now();
            const metrics = this.writer.getMetrics(filesProcessedCount, pendingUrls.length);
            const tokenMillion = (metrics.totalTokens / 1_000_000).toFixed(2);
            const tokenHourM = (metrics.currentThroughputTokensHour / 1_000_000).toFixed(1);
            log(`[COMMON CRAWL]   ⏳ Retained: ${metrics.docsRetained.toLocaleString()} docs (~${tokenMillion}M tokens) | Rate: ${metrics.currentThroughputTokensSec.toLocaleString()} tok/s (~${tokenHourM}M tok/hr) | Shards: ${metrics.shardsCount}`);
          }
        }

        filesProcessedCount++;
        checkpoint.completedWetFiles.push(wetUrl);
        checkpoint.totalRecordsProcessed = this.writer.warcRecordsScanned;
        checkpoint.totalDocsRetained = this.writer.docsRetained;
        checkpoint.totalDocsRejected = this.writer.docsRejected;
        checkpoint.totalEstimatedTokens = this.writer.totalTokens;
        await this.manifestResolver.saveCheckpoint(checkpoint);

      } catch (err: any) {
        log(`[COMMON CRAWL Warning] Failed segment "${fileName}": ${err.message}`);
      }
    };

    // Execute concurrently across worker pool
    const tasks = pendingUrls.map((url) => limit(() => processSingleWetFile(url)));
    await Promise.all(tasks);

    await this.writer.close();
    const finalMetrics = this.writer.getMetrics(filesProcessedCount, pendingUrls.length);

    this.printSummaryReport(finalMetrics, log);
    return finalMetrics;
  }

  private printSummaryReport(m: IngestionMetrics, log: (msg: string) => void): void {
    const elapsedMinutes = Math.floor(m.elapsedSeconds / 60);
    const elapsedSecs = m.elapsedSeconds % 60;
    const rejectRate = m.warcRecordsScanned > 0 ? ((m.docsRejected / m.warcRecordsScanned) * 100).toFixed(1) : '0';
    const dupRate = m.docsRetained > 0 ? ((m.exactDuplicateHashes / (m.docsRetained + m.exactDuplicateHashes)) * 100).toFixed(1) : '0';

    log('\n======================================================================');
    log('               📊 COMMON CRAWL INGESTION SUMMARY REPORT               ');
    log('======================================================================');
    log(`Crawl Release            : ${this.config.crawlId}`);
    log(`WET Files Processed      : ${m.wetFilesProcessed} / ${m.totalWetFiles}`);
    log(`WARC Records Scanned     : ${m.warcRecordsScanned.toLocaleString()}`);
    log(`Documents Retained       : ${m.docsRetained.toLocaleString()}`);
    log(`Documents Rejected       : ${m.docsRejected.toLocaleString()} (${rejectRate}%)`);
    log(`Exact Duplicate Hashes   : ${m.exactDuplicateHashes.toLocaleString()} (${dupRate}%)`);
    log('----------------------------------------------------------------------');
    log(`Total Characters         : ${m.totalChars.toLocaleString()} chars (${(m.totalChars / (1024 * 1024)).toFixed(2)} MB)`);
    log(`Total Words              : ${m.totalWords.toLocaleString()} words`);
    log(`Total Estimated Tokens   : ~${m.totalTokens.toLocaleString()} tokens (~${(m.totalTokens / 1_000_000).toFixed(2)}M)`);
    log(`Average Quality Score    : ${m.avgQualityScore}`);
    log(`Active Shards Written    : ${m.shardsCount}`);
    log('----------------------------------------------------------------------');
    log(`Elapsed Time             : ${elapsedMinutes}m ${elapsedSecs}s`);
    log(`Average Speed            : ${m.currentThroughputTokensSec.toLocaleString()} tokens/sec`);
    log(`Throughput Rate          : ~${(m.currentThroughputTokensHour / 1_000_000).toFixed(1)} Million tokens/hour`);
    log(`Target Met               : ${m.totalTokens >= this.config.targetTokens ? 'YES (Target Tokens Met! ✅)' : 'COMPLETED WET BATCH'}`);
    log('======================================================================\n');
  }
}
