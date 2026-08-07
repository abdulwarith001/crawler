import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import { GitHubCollector } from '../../src/plugins/github/githubCollector.js';
import { GitCloneDownloader } from '../../src/plugins/github/git/gitCloneDownloader.js';
import { MockGitHubClient } from './githubClient.test.js';
import { ICommitCache } from '../../src/plugins/github/cache/cacheInterface.js';

class MemoryCommitCache implements ICommitCache {
  private map = new Map<string, string>();
  async getCommitSha(repo: string) { return this.map.get(repo.toLowerCase()) || null; }
  async setCommitSha(repo: string, sha: string) { this.map.set(repo.toLowerCase(), sha); }
  async hasChanged(repo: string, sha: string) { return this.map.get(repo.toLowerCase()) !== sha; }
  async clear() { this.map.clear(); }
}

describe('GitHubCollector Automatic Cleanup', () => {
  const testOutputDir = path.join(process.cwd(), '.test-output-cleanup');
  const testCacheDir = path.join(process.cwd(), '.test-cache-cleanup');
  const repoCloneDir = path.join(testCacheDir, 'repos', 'facebook_react');
  const mockClient = new MockGitHubClient();
  let cache: MemoryCommitCache;

  beforeEach(async () => {
    cache = new MemoryCommitCache();
    await fs.mkdir(path.join(repoCloneDir, 'src'), { recursive: true });
    await fs.writeFile(path.join(repoCloneDir, 'src', 'index.ts'), 'export const a = 1;');

    vi.spyOn(GitCloneDownloader.prototype, 'clone').mockResolvedValue({
      localPath: repoCloneDir,
      cloned: true,
      branch: 'main',
      commitSha: 'mocksha123',
    });

    vi.spyOn(GitCloneDownloader.prototype, 'removeClone').mockImplementation(async (p: string) => {
      await fs.rm(p, { recursive: true, force: true });
    });
  });

  afterEach(async () => {
    await fs.rm(testOutputDir, { recursive: true, force: true });
    await fs.rm(testCacheDir, { recursive: true, force: true });
  });

  it('should remove cloned repository directory when cleanupRepositoryAfterProcessing is true', async () => {
    const collector = new GitHubCollector(
      {
        downloadStrategy: 'git',
        outputDir: testOutputDir,
        cacheDir: testCacheDir,
        cacheDirectory: path.join(testCacheDir, 'repos'),
        cleanupRepositoryAfterProcessing: true,
      },
      mockClient,
      cache
    );

    const logMessages: string[] = [];
    const datasets = await collector.collect(['facebook/react'], (m) => logMessages.push(m));

    expect(datasets).toHaveLength(1);
    expect(logMessages.some((m) => m.includes('[Write] facebook/react'))).toBe(true);
    expect(logMessages.some((m) => m.includes('[Cleanup] facebook/react: Removing cloned repository...'))).toBe(true);
    expect(logMessages.some((m) => m.includes('[Cleanup] facebook/react: Done'))).toBe(true);

    // Verify dataset is saved to disk
    const savedFile = path.join(testOutputDir, 'facebook_react.json');
    const exists = await fs.stat(savedFile);
    expect(exists.isFile()).toBe(true);

    // Verify cloned repository directory is removed
    await expect(fs.stat(repoCloneDir)).rejects.toThrow();
  });

  it('should preserve cloned repository directory when cleanupRepositoryAfterProcessing is false', async () => {
    const collector = new GitHubCollector(
      {
        downloadStrategy: 'git',
        outputDir: testOutputDir,
        cacheDir: testCacheDir,
        cacheDirectory: path.join(testCacheDir, 'repos'),
        cleanupRepositoryAfterProcessing: false,
      },
      mockClient,
      cache
    );

    const datasets = await collector.collect(['facebook/react']);

    expect(datasets).toHaveLength(1);

    // Verify cloned repository directory remains intact
    const stat = await fs.stat(repoCloneDir);
    expect(stat.isDirectory()).toBe(true);
  });
});
