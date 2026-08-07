import { IGitHubClient } from '../client/githubClientInterface.js';
import { ICommitCache } from '../cache/cacheInterface.js';
import { CompositeFileFilter, FilterStats } from '../filters/compositeFilter.js';
import { TreeWalker } from './treeWalker.js';
import { FileDownloader } from './fileDownloader.js';
import { RepositoryRef, RawRepositoryDataset } from '../types/index.js';
import { CollectorConfig } from '../config/collectorConfig.js';

export interface RepositoryDownloadResult {
  dataset: RawRepositoryDataset | null;
  skippedUnchanged: boolean;
  stats?: FilterStats;
  downloadedFileCount: number;
  skippedFileCount: number;
  localPath?: string;
}

/**
 * RepositoryDownloader Responsibility:
 * Orchestrate the complete single-repository collection pipeline:
 * 1. Fetch metadata & check commit SHA cache
 * 2. Walk Git tree & apply file filters
 * 3. Download accepted files concurrently
 * 4. Persist updated SHA to cache
 */
export class RepositoryDownloader {
  private readonly treeWalker: TreeWalker;
  private readonly fileDownloader: FileDownloader;

  constructor(
    private readonly client: IGitHubClient,
    private readonly filter: CompositeFileFilter,
    private readonly cache: ICommitCache,
    config: CollectorConfig
  ) {
    this.treeWalker = new TreeWalker(client, filter);
    this.fileDownloader = new FileDownloader(client, config.concurrency);
  }

  /**
   * Downloads a single GitHub repository dataset.
   *
   * @param ref RepositoryRef object ({ owner, repo })
   * @returns RepositoryDownloadResult
   */
  public async download(
    ref: RepositoryRef,
    onFileProgress?: (completedCount: number, totalCount: number, filePath: string) => void
  ): Promise<RepositoryDownloadResult> {
    const meta = await this.client.getRepositoryMetadata(ref.owner, ref.repo);

    // 1. Incremental cache check
    const hasChanged = await this.cache.hasChanged(meta.repository, meta.commitSha);
    if (!hasChanged) {
      return {
        dataset: null,
        skippedUnchanged: true,
        downloadedFileCount: 0,
        skippedFileCount: 0,
      };
    }

    // 2. Walk tree & apply filters
    const treeResult = await this.treeWalker.walk(ref.owner, ref.repo, meta.commitSha);

    // 3. Download accepted source files
    const files = await this.fileDownloader.downloadFiles(
      ref.owner,
      ref.repo,
      treeResult.accepted,
      meta.commitSha,
      onFileProgress
    );

    // 4. Update commit cache
    await this.cache.setCommitSha(meta.repository, meta.commitSha);

    const dataset: RawRepositoryDataset = {
      ...meta,
      files,
    };

    return {
      dataset,
      skippedUnchanged: false,
      stats: treeResult.stats,
      downloadedFileCount: files.length,
      skippedFileCount: treeResult.stats.skippedCount,
    };
  }
}
