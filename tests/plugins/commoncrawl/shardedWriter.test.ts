import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'fs/promises';
import path from 'path';
import { ShardedWriter } from '../../../src/plugins/commoncrawl/storage/shardedWriter.js';
import { CommonCrawlConfigSchema } from '../../../src/plugins/commoncrawl/types/index.js';

describe('ShardedWriter & textHash deduplication', () => {
  const testDir = 'output/test_cc_shards';

  beforeEach(async () => {
    await fs.rm(testDir, { recursive: true, force: true });
  });

  afterEach(async () => {
    await fs.rm(testDir, { recursive: true, force: true });
  });

  it('computes deterministic SHA-256 hash and writes rolling shard JSONL', async () => {
    const config = CommonCrawlConfigSchema.parse({
      outputDir: testDir,
      documentsPerShard: 2,
    });

    const writer = new ShardedWriter(config);
    await writer.init();

    const doc1 = await writer.writeDocument(
      'https://example.com/1',
      'Quantum Theory',
      'Quantum mechanics is a fundamental theory in physics that provides a description of the physical properties of nature at the scale of atoms and subatomic particles.',
      0.75,
      new Date().toISOString()
    );

    expect(doc1).not.toBeNull();
    expect(doc1?.textHash).toBeDefined();
    expect(doc1?.textHash.length).toBe(64); // SHA-256 hex length

    // Exact duplicate text should be rejected
    const dupDoc = await writer.writeDocument(
      'https://example.com/mirror',
      'Quantum Theory Mirror',
      'Quantum mechanics is a fundamental theory in physics that provides a description of the physical properties of nature at the scale of atoms and subatomic particles.',
      0.75,
      new Date().toISOString()
    );

    expect(dupDoc).toBeNull();
    expect(writer.exactDuplicateHashes).toBe(1);

    await writer.close();

    const files = await fs.readdir(testDir);
    expect(files.some((f) => f.startsWith('cc_shard_'))).toBe(true);
  });
});
