import { describe, it, expect, beforeEach } from 'vitest';
import { MockGitHubClient } from './githubClient.test.js';
import { CollectorConfigLoader } from '../../src/plugins/github/config/configLoader.js';
import { CompositeFileFilter } from '../../src/plugins/github/filters/compositeFilter.js';
import { TreeWalker } from '../../src/plugins/github/downloader/treeWalker.js';
import { FileDownloader } from '../../src/plugins/github/downloader/fileDownloader.js';
import { RepositoryDownloader } from '../../src/plugins/github/downloader/repositoryDownloader.js';
import { ICommitCache } from '../../src/plugins/github/cache/cacheInterface.js';

class MemoryCommitCache implements ICommitCache {
  private map = new Map<string, string>();
  async getCommitSha(repo: string) { return this.map.get(repo.toLowerCase()) || null; }
  async setCommitSha(repo: string, sha: string) { this.map.set(repo.toLowerCase(), sha); }
  async hasChanged(repo: string, sha: string) { return this.map.get(repo.toLowerCase()) !== sha; }
  async clear() { this.map.clear(); }
}

describe('TreeWalker', () => {
  const config = new CollectorConfigLoader().load();
  const filter = new CompositeFileFilter(config);
  const mockClient = new MockGitHubClient();

  it('should walk tree and filter out node_modules', async () => {
    const walker = new TreeWalker(mockClient, filter);
    const result = await walker.walk('facebook', 'react', 'main');

    expect(result.accepted).toHaveLength(2); // src/index.ts, package.json
    expect(result.accepted.some((f) => f.path.includes('node_modules'))).toBe(false);
    expect(result.stats.skippedCount).toBe(1);
  });
});

describe('FileDownloader', () => {
  const mockClient = new MockGitHubClient();
  const downloader = new FileDownloader(mockClient, 2);

  it('should download files concurrently and attach language metadata', async () => {
    const entries = [
      { path: 'src/index.ts', mode: '100644', type: 'blob' as const, sha: 'sha1', size: 100, url: 'http' },
      { path: 'script.py', mode: '100644', type: 'blob' as const, sha: 'sha2', size: 200, url: 'http' },
    ];

    const files = await downloader.downloadFiles('facebook', 'react', entries);

    expect(files).toHaveLength(2);
    expect(files[0].language).toBe('TypeScript');
    expect(files[1].language).toBe('Python');
  });
});

describe('RepositoryDownloader', () => {
  const config = new CollectorConfigLoader().load();
  const filter = new CompositeFileFilter(config);
  const mockClient = new MockGitHubClient();
  let cache: MemoryCommitCache;

  beforeEach(() => {
    cache = new MemoryCommitCache();
  });

  it('should execute full repository download pipeline', async () => {
    const repoDownloader = new RepositoryDownloader(mockClient, filter, cache, config);
    const result = await repoDownloader.download({ owner: 'facebook', repo: 'react' });

    expect(result.skippedUnchanged).toBe(false);
    expect(result.dataset).not.toBeNull();
    expect(result.dataset?.repository).toBe('facebook/react');
    expect(result.dataset?.files).toHaveLength(2);
  });

  it('should skip unchanged repository on second run', async () => {
    const repoDownloader = new RepositoryDownloader(mockClient, filter, cache, config);

    // Run 1: downloads
    await repoDownloader.download({ owner: 'facebook', repo: 'react' });

    // Run 2: cached -> skips
    const secondResult = await repoDownloader.download({ owner: 'facebook', repo: 'react' });

    expect(secondResult.skippedUnchanged).toBe(true);
    expect(secondResult.dataset).toBeNull();
  });
});
