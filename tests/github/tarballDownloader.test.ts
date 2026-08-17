import { describe, it, expect, vi } from 'vitest';
import { TarballRepositoryDownloader } from '../../src/plugins/github/downloader/tarballRepositoryDownloader.js';
import { CollectorConfigLoader } from '../../src/plugins/github/config/configLoader.js';
import { CompositeFileFilter } from '../../src/plugins/github/filters/compositeFilter.js';

describe('TarballRepositoryDownloader', () => {
  const config = new CollectorConfigLoader().load({ downloadStrategy: 'tarball' });
  const filter = new CompositeFileFilter(config);

  const mockClient: any = {
    getRepositoryMetadata: vi.fn().mockResolvedValue({
      repository: 'test-owner/test-repo',
      owner: 'test-owner',
      branch: 'main',
      commitSha: 'abc1234',
    }),
  };

  const mockCache: any = {
    hasChanged: vi.fn().mockResolvedValue(false),
    setCommitSha: vi.fn().mockResolvedValue(undefined),
  };

  it('skips repository if commit SHA has not changed', async () => {
    const downloader = new TarballRepositoryDownloader(
      mockClient,
      filter,
      mockCache,
      config,
      () => {}
    );

    const result = await downloader.download({ owner: 'test-owner', repo: 'test-repo' });
    expect(result.skippedUnchanged).toBe(true);
    expect(result.dataset).toBeNull();
  });
});
