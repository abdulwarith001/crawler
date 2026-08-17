import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'fs/promises';
import { GitHubDiscoveryEngine } from '../../../../src/plugins/github/discovery/githubDiscoveryEngine.js';
import { GitHubDiscoveryConfigSchema } from '../../../../src/plugins/github/discovery/types/index.js';

describe('GitHubDiscoveryEngine & Manifest Generation', () => {
  const testDir = 'output/test_github_discovery';

  beforeEach(async () => {
    await fs.rm(testDir, { recursive: true, force: true });
  });

  afterEach(async () => {
    await fs.rm(testDir, { recursive: true, force: true });
  });

  it('runs discovery on seeds and generates selected.jsonl and candidates.jsonl', async () => {
    const config = GitHubDiscoveryConfigSchema.parse({
      outputDir: testDir,
      maxPagesPerQuery: 0, // skip live API in unit test, test seeds & pipeline
    });

    const engine = new GitHubDiscoveryEngine(config);
    const summary = await engine.runDiscovery(undefined, () => {});

    expect(summary.totalSelected).toBeGreaterThanOrEqual(10);
    expect(summary.totalEstimatedTokens).toBeGreaterThan(1000000);

    const files = await fs.readdir(testDir);
    expect(files).toContain('selected.jsonl');
    expect(files).toContain('candidates.jsonl');
    expect(files).toContain('rejected.jsonl');
  });
});
