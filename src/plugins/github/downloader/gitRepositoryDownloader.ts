import { IGitHubClient } from '../client/githubClientInterface.js';
import { ICommitCache } from '../cache/cacheInterface.js';
import { CompositeFileFilter, FilterStats } from '../filters/compositeFilter.js';
import { GitCloneDownloader } from '../git/gitCloneDownloader.js';
import { RepositoryScanner } from '../scanner/repositoryScanner.js';
import { DiskFileReader } from '../reader/fileReader.js';
import { RepositoryRef, RawRepositoryDataset } from '../types/index.js';
import { CollectorConfig } from '../config/collectorConfig.js';
import { RepositoryDownloadResult } from './repositoryDownloader.js';
import { CollectionLogger, LogCallback } from '../utils/logger.js';

/**
 * GitRepositoryDownloader Responsibility:
 * Orchestrates the git-clone-based single-repository collection pipeline:
 * 1. Fetch metadata from GitHub API (for rich metadata)
 * 2. Check commit SHA cache
 * 3. Clone or update repository via GitCloneDownloader
 * 4. Scan filesystem via RepositoryScanner
 * 5. Filter via CompositeFileFilter
 * 6. Read from disk via DiskFileReader
 * 7. Update commit cache
 * 8. Return RepositoryDownloadResult (identical shape to the API-based downloader)
 */
export class GitRepositoryDownloader {
  private readonly gitClone: GitCloneDownloader;
  private readonly scanner: RepositoryScanner;
  private readonly reader: DiskFileReader;
  private readonly logger: CollectionLogger;

  constructor(
    private readonly client: IGitHubClient,
    private readonly filter: CompositeFileFilter,
    private readonly cache: ICommitCache,
    private readonly config: CollectorConfig,
    logCallback?: LogCallback
  ) {
    this.gitClone = new GitCloneDownloader(config.retryCount);
    this.scanner = new RepositoryScanner();
    this.reader = new DiskFileReader(config.parallelReaders);
    this.logger = new CollectionLogger(logCallback || console.log);
  }

  /**
   * Downloads a single repository dataset using git clone mode.
   *
   * @param ref RepositoryRef object ({ owner, repo })
   * @param onFileProgress Optional per-file progress callback
   * @returns RepositoryDownloadResult (same shape as API-mode downloader)
   */
  public async download(
    ref: RepositoryRef,
    onFileProgress?: (completedCount: number, totalCount: number, filePath: string) => void
  ): Promise<RepositoryDownloadResult> {
    const repoName = `${ref.owner}/${ref.repo}`;

    // 1. Fetch metadata from GitHub API if available, fallback to Git metadata on failure
    let meta: Partial<RawRepositoryDataset> = {
      repository: repoName,
      owner: ref.owner,
      branch: 'main',
      commitSha: '',
      license: 'Unknown',
      stars: 0,
      forks: 0,
      primaryLanguage: 'Unknown',
      topics: [],
      description: null,
    };

    try {
      const apiMeta = await this.client.getRepositoryMetadata(ref.owner, ref.repo);
      meta = { ...meta, ...apiMeta };
    } catch (apiErr) {
      this.logger.repositorySkipped(
        repoName,
        `API metadata fetch failed (${apiErr instanceof Error ? apiErr.message : String(apiErr)}) — falling back to Git-only mode`
      );
    }

    // 2. Clone or update repository
    this.logger.repositoryCloning(repoName);
    const cloneResult = await this.gitClone.clone({
      owner: ref.owner,
      repo: ref.repo,
      branch: meta.branch,
      depth: this.config.cloneDepth,
      targetDir: this.config.cacheDirectory,
      update: this.config.updateRepositories,
    });

    const activeCommitSha = meta.commitSha || cloneResult.commitSha;
    const activeBranch = cloneResult.branch || meta.branch || 'main';

    meta.commitSha = activeCommitSha;
    meta.branch = activeBranch;

    // 3. Incremental cache check
    const hasChanged = await this.cache.hasChanged(repoName, activeCommitSha);
    if (!hasChanged) {
      return {
        dataset: null,
        skippedUnchanged: true,
        downloadedFileCount: 0,
        skippedFileCount: 0,
      };
    }

    if (cloneResult.cloned) {
      this.logger.repositoryCloned(repoName);
    } else {
      this.logger.repositoryUpdated(repoName);
    }

    // 4. Scan filesystem
    const scannedFiles = await this.scanner.scan(cloneResult.localPath, {
      respectGitIgnore: this.config.respectGitIgnore,
    });
    this.logger.filesScanned(repoName, scannedFiles.length);

    // 5. Filter files
    this.filter.resetStats();
    const acceptedFiles = scannedFiles.filter((file) => {
      const result = this.filter.shouldKeep({
        path: file.path,
        sizeBytes: file.sizeBytes,
      });
      return result.allowed;
    });
    const filterStats: FilterStats = this.filter.getStats();
    this.logger.filesFiltered(repoName, filterStats.acceptedCount, filterStats.skippedCount);

    // 6. Read from disk
    const files = await this.reader.readFiles(
      cloneResult.localPath,
      acceptedFiles,
      onFileProgress
    );
    this.logger.filesProcessed(repoName, files.length);

    // 7. Update commit cache
    await this.cache.setCommitSha(meta.repository || repoName, meta.commitSha || cloneResult.commitSha);

    const dataset: RawRepositoryDataset = {
      repository: meta.repository || repoName,
      owner: meta.owner || ref.owner,
      branch: meta.branch || cloneResult.branch || 'main',
      commitSha: meta.commitSha || cloneResult.commitSha,
      license: meta.license || 'Unknown',
      stars: meta.stars ?? 0,
      forks: meta.forks ?? 0,
      primaryLanguage: meta.primaryLanguage || 'Unknown',
      topics: meta.topics || [],
      description: meta.description || null,
      repositorySize: meta.repositorySize,
      lastUpdated: meta.lastUpdated,
      openIssues: meta.openIssues,
      files,
    };

    return {
      dataset,
      skippedUnchanged: false,
      stats: filterStats,
      downloadedFileCount: files.length,
      skippedFileCount: filterStats.skippedCount,
      localPath: cloneResult.localPath,
    };
  }
}
