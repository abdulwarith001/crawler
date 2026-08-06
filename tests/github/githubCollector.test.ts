import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import { GitHubCollector } from '../../src/plugins/github/githubCollector.js';
import { MockGitHubClient } from './githubClient.test.js';
import { ICommitCache } from '../../src/plugins/github/cache/cacheInterface.js';

class MemoryCommitCache implements ICommitCache {
  private map = new Map<string, string>();
  async getCommitSha(repo: string) { return this.map.get(repo.toLowerCase()) || null; }
  async setCommitSha(repo: string, sha: string) { this.map.set(repo.toLowerCase(), sha); }
  async hasChanged(repo: string, sha: string) { return this.map.get(repo.toLowerCase()) !== sha; }
  async clear() { this.map.clear(); }
}

describe('GitHubCollector', () => {
  const testOutputDir = path.join(process.cwd(), '.test-output-github');
  const mockClient = new MockGitHubClient();
  let cache: MemoryCommitCache;

  beforeEach(() => {
    cache = new MemoryCommitCache();
  });

  afterEach(async () => {
    try {
      await fs.rm(testOutputDir, { recursive: true, force: true });
    } catch {
      // Ignore cleanup error
    }
  });

  it('should run full batch collection and emit progress messages', async () => {
    const collector = new GitHubCollector(
      { outputDir: testOutputDir },
      mockClient,
      cache
    );

    const progressMessages: string[] = [];
    const onProgress = (msg: string) => progressMessages.push(msg);

    const datasets = await collector.collect(['facebook/react', 'nodejs/node'], onProgress);

    expect(datasets).toHaveLength(2);
    expect(progressMessages.some((m) => m.includes('Found 2 repositories.'))).toBe(true);
    expect(progressMessages.some((m) => m.includes('Finished repository: facebook/react'))).toBe(true);
    expect(progressMessages.some((m) => m.includes('2 / 2'))).toBe(true);

    // Verify disk files
    const repoExists1 = await fs.stat(path.join(testOutputDir, 'facebook_react.json'));
    const repoExists2 = await fs.stat(path.join(testOutputDir, 'nodejs_node.json'));
    expect(repoExists1.isFile()).toBe(true);
    expect(repoExists2.isFile()).toBe(true);
  });

  it('should be resilient and continue if one repository throws an error', async () => {
    const errorClient = new MockGitHubClient();
    vi.spyOn(errorClient, 'getGitTree').mockRejectedValueOnce(new Error('Network Timeout'));

    const collector = new GitHubCollector(
      { outputDir: testOutputDir },
      errorClient,
      cache
    );

    const progressMessages: string[] = [];
    const datasets = await collector.collect(['failing/repo', 'facebook/react'], (m) => progressMessages.push(m));

    expect(datasets).toHaveLength(1);
    expect(datasets[0].repository).toBe('facebook/react');
    expect(progressMessages.some((m) => m.includes('Failed to collect repository "failing/repo"'))).toBe(true);
  });
});
