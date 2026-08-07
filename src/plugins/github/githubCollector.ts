import fs from 'node:fs/promises';
import path from 'node:path';
import pLimit from 'p-limit';
import { RepositoryInputParser } from './models/repositoryInput.js';
import { CollectorConfigLoader } from './config/configLoader.js';
import { CollectorConfig, CollectorConfigInput } from './config/collectorConfig.js';
import { CompositeFileFilter } from './filters/compositeFilter.js';
import { GitHubClient } from './client/githubClient.js';
import { IGitHubClient } from './client/githubClientInterface.js';
import { FsCommitCache } from './cache/fsCommitCache.js';
import { ICommitCache } from './cache/cacheInterface.js';
import { RepositoryDownloader } from './downloader/repositoryDownloader.js';
import { GitRepositoryDownloader } from './downloader/gitRepositoryDownloader.js';
import { CollectionLogger } from './utils/logger.js';
import { RawRepositoryDataset } from './types/index.js';

export type ProgressCallback = (message: string) => void;

/**
 * GitHubCollector Master Orchestrator:
 * Entrypoint facade managing multi-repository collection batching, progress reporting,
 * resilience against individual repo failures, and dataset export.
 */
export class GitHubCollector {
  private readonly config: CollectorConfig;
  private readonly inputParser: RepositoryInputParser;
  private readonly filter: CompositeFileFilter;
  private readonly client: IGitHubClient;
  private readonly cache: ICommitCache;
  private readonly downloader: RepositoryDownloader | GitRepositoryDownloader;

  constructor(
    configOverrides: CollectorConfigInput = {},
    customClient?: IGitHubClient,
    customCache?: ICommitCache
  ) {
    this.config = new CollectorConfigLoader().load(configOverrides);
    this.inputParser = new RepositoryInputParser();
    this.filter = new CompositeFileFilter(this.config);

    this.client = customClient || new GitHubClient(this.config);
    this.cache = customCache || new FsCommitCache(this.config);

    if (this.config.downloadStrategy === 'git') {
      this.downloader = new GitRepositoryDownloader(
        this.client,
        this.filter,
        this.cache,
        this.config
      );
    } else {
      this.downloader = new RepositoryDownloader(
        this.client,
        this.filter,
        this.cache,
        this.config
      );
    }
  }

  /**
   * Runs batch collection across given repository inputs.
   *
   * @param input Raw repository input (JSON string, array of strings, or array of objects)
   * @param onProgress Optional callback for real-time progress updates
   * @returns Array of collected RawRepositoryDataset objects
   */
  public async collect(
    input: unknown,
    onProgress?: ProgressCallback
  ): Promise<RawRepositoryDataset[]> {
    const log = (msg: string) => {
      if (onProgress) onProgress(msg);
      else console.log(msg);
    };

    log('Loading repository list...');
    const repos = this.inputParser.parse(input);
    const total = repos.length;
    log(`Found ${total} ${total === 1 ? 'repository' : 'repositories'}.`);

    const startTime = Date.now();
    const datasets: RawRepositoryDataset[] = [];
    const repoLimit = pLimit(this.config.parallelDownloads);
    let completedRepoCount = 0;
    let skippedRepoCount = 0;
    let failedRepoCount = 0;
    let totalFilesProcessed = 0;
    let totalFilesSkipped = 0;

    const repoTasks = repos.map((ref) =>
      repoLimit(async () => {
        const repoName = `${ref.owner}/${ref.repo}`;
        log(`\nDownloading repository tree: ${repoName}...`);

        try {
          const result = await this.downloader.download(ref, (completed, totalFiles, filePath) => {
            log(`  [${repoName}] File ${completed}/${totalFiles}: ${filePath}`);
          });

          completedRepoCount++;
          const repoProgress = `${completedRepoCount} / ${total}`;

          if (result.skippedUnchanged) {
            skippedRepoCount++;
            log(`Skipped repository ${repoName} (Commit SHA unchanged). [${repoProgress}]`);
            return;
          }

          if (result.dataset) {
            datasets.push(result.dataset);
            totalFilesProcessed += result.downloadedFileCount;
            totalFilesSkipped += result.skippedFileCount;
            log(`Finished repository: ${repoName} (Downloaded ${result.downloadedFileCount} files, Skipped ${result.skippedFileCount} files). [${repoProgress}]`);
          }
        } catch (err) {
          completedRepoCount++;
          failedRepoCount++;
          log(`[GitHubCollector Error] Failed to collect repository "${repoName}": ${err instanceof Error ? err.message : String(err)}`);
        }
      })
    );

    await Promise.all(repoTasks);

    if (datasets.length > 0) {
      await this.saveDatasets(datasets, log);
    }

    // Summary logging
    const collectionLogger = new CollectionLogger(log);
    collectionLogger.collectionSummary({
      totalRepositories: total,
      processedRepositories: datasets.length,
      skippedRepositories: skippedRepoCount,
      failedRepositories: failedRepoCount,
      totalFiles: totalFilesProcessed,
      skippedFiles: totalFilesSkipped,
      outputEntries: datasets.length,
      elapsedMs: Date.now() - startTime,
    });

    return datasets;
  }

  /**
   * Persists collected datasets to the configured output directory.
   */
  private async saveDatasets(datasets: RawRepositoryDataset[], log: ProgressCallback): Promise<void> {
    try {
      await fs.mkdir(this.config.outputDir, { recursive: true });

      // Save individual repo datasets
      for (const ds of datasets) {
        const safeName = ds.repository.replace('/', '_');
        const repoPath = path.join(this.config.outputDir, `${safeName}.json`);
        await fs.writeFile(repoPath, JSON.stringify(ds, null, 2), 'utf-8');
      }

      log(`\nSuccessfully exported ${datasets.length} repository ${datasets.length === 1 ? 'dataset' : 'datasets'} to "${this.config.outputDir}".`);
    } catch (err) {
      log(`[GitHubCollector Error] Failed to save output datasets to disk: ${err instanceof Error ? err.message : String(err)}`);
    }
  }
}
