import fs from 'fs/promises';
import path from 'path';
import type { RawRedditSubmission, RedditConfig, SubredditCollectionResult } from '../types/index.js';
import { RedditArchiveClient } from '../client/redditArchiveClient.js';

export class RedditCollector {
  private config: RedditConfig;
  private client: RedditArchiveClient;

  constructor(config: RedditConfig) {
    this.config = config;
    this.client = new RedditArchiveClient(config);
  }

  public async collectAll(
    log: (msg: string) => void = console.log
  ): Promise<SubredditCollectionResult[]> {
    log(`[REDDIT COLLECTOR] 🚀 Starting Incremental Stream Reddit harvesting across ${this.config.subreddits.length} subreddit(s)...`);
    await fs.mkdir(this.config.outputDir, { recursive: true });

    // 1. Pre-load existing subreddits from disk to resume seamlessly
    const initialBuckets = new Map<string, RawRedditSubmission[]>();
    let preloadedCount = 0;

    for (const sub of this.config.subreddits) {
      const subLower = sub.trim().toLowerCase();
      const fileName = `${subLower.replace(/[^a-z0-9_-]/g, '_')}.json`;
      const filePath = path.join(this.config.outputDir, fileName);

      try {
        const raw = await fs.readFile(filePath, 'utf-8');
        const existing: RawRedditSubmission[] = JSON.parse(raw);
        if (Array.isArray(existing) && existing.length > 0) {
          initialBuckets.set(subLower, existing);
          preloadedCount += existing.length;
          if (existing.length >= this.config.maxItemsPerSubreddit) {
            log(`[REDDIT COLLECTOR] ⚡ r/${sub} already has full quota (${existing.length} items) — completed!`);
          } else {
            log(`[REDDIT COLLECTOR] 🔄 r/${sub} resuming with ${existing.length} existing items...`);
          }
        }
      } catch {
        initialBuckets.set(subLower, []);
      }
    }

    // 2. Real-time flush callback when ANY subreddit fills its quota
    const savedSubs = new Set<string>();

    const onSubredditCompleted = async (sub: string, items: RawRedditSubmission[]) => {
      const fileName = `${sub.replace(/[^a-z0-9_-]/g, '_')}.json`;
      const filePath = path.join(this.config.outputDir, fileName);
      await fs.writeFile(filePath, JSON.stringify(items, null, 2), 'utf-8');
      savedSubs.add(sub);
      log(`[REDDIT COLLECTOR] 💾 [QUOTA MET] Saved full quota (${items.length} discussions) for r/${sub} -> "${filePath}"`);
    };

    let lastLoggedTotal = 0;
    const bucketMap = await this.client.streamAllSubreddits(
      initialBuckets,
      onSubredditCompleted,
      (counts, total, scannedLines) => {
        if (total - lastLoggedTotal >= 20 || scannedLines % 40000 === 0) {
          lastLoggedTotal = total;
          const quota = this.config.maxItemsPerSubreddit;
          const active = Object.entries(counts)
            .filter(([_, v]) => v < quota)
            .slice(0, 4)
            .map(([k, v]) => `r/${k}: ${v}/${quota}`);
          const completedCount = Object.values(counts).filter((v) => v >= quota).length;
          const status = active.length > 0 ? active.join(' | ') : 'All quotas met!';
          log(`[REDDIT COLLECTOR]   ⏳ Scanned ${(scannedLines / 1000).toFixed(0)}k stream rows | [${completedCount}/${this.config.subreddits.length} subreddits done] (${status})`);
        }
      },
      (statusMsg) => {
        log(`[REDDIT COLLECTOR] ${statusMsg}`);
      }
    );

    // 3. Final flush for all subreddits
    const results: SubredditCollectionResult[] = [];

    for (const sub of this.config.subreddits) {
      const subLower = sub.trim().toLowerCase();
      const items = bucketMap.get(subLower) || [];

      const fileName = `${subLower.replace(/[^a-z0-9_-]/g, '_')}.json`;
      const filePath = path.join(this.config.outputDir, fileName);

      if (!savedSubs.has(subLower) || items.length > (initialBuckets.get(subLower)?.length || 0)) {
        await fs.writeFile(filePath, JSON.stringify(items, null, 2), 'utf-8');
        log(`[REDDIT COLLECTOR] ✅ Saved ${items.length} discussions from r/${sub} -> "${filePath}"`);
      }

      results.push({
        subreddit: sub,
        totalCollected: items.length,
        filePath,
      });
    }

    const grandTotal = results.reduce((sum, r) => sum + r.totalCollected, 0);
    log(`[REDDIT COLLECTOR] 🎉 Finished! Total ${grandTotal} discussions available across ${results.length} subreddits.`);
    return results;
  }
}
