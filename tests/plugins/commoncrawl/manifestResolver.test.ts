import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'fs/promises';
import { ManifestResolver } from '../../../src/plugins/commoncrawl/client/manifestResolver.js';
import { CommonCrawlConfigSchema } from '../../../src/plugins/commoncrawl/types/index.js';

describe('ManifestResolver & Checkpoint Tracker', () => {
  const testDir = 'output/test_cc_manifest';

  beforeEach(async () => {
    await fs.rm(testDir, { recursive: true, force: true });
  });

  afterEach(async () => {
    await fs.rm(testDir, { recursive: true, force: true });
  });

  it('loads and updates checkpoint state', async () => {
    const config = CommonCrawlConfigSchema.parse({
      outputDir: testDir,
      crawlId: 'CC-MAIN-2024-51',
    });

    const resolver = new ManifestResolver(config);
    const initialCheckpoint = await resolver.loadCheckpoint();

    expect(initialCheckpoint.crawlId).toBe('CC-MAIN-2024-51');
    expect(initialCheckpoint.completedWetFiles).toEqual([]);

    initialCheckpoint.completedWetFiles.push('crawl-data/CC-MAIN-2024-51/segments/1.warc.wet.gz');
    initialCheckpoint.totalEstimatedTokens = 15000000;
    await resolver.saveCheckpoint(initialCheckpoint);

    const reloaded = await resolver.loadCheckpoint();
    expect(reloaded.completedWetFiles.length).toBe(1);
    expect(reloaded.totalEstimatedTokens).toBe(15000000);
  });
});
