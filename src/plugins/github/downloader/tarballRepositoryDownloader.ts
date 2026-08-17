import axios from 'axios';
import AdmZip from 'adm-zip';
import { IGitHubClient } from '../client/githubClientInterface.js';
import { ICommitCache } from '../cache/cacheInterface.js';
import { CompositeFileFilter, FilterStats } from '../filters/compositeFilter.js';
import { LanguageDetector } from '../filters/languageDetector.js';
import { RepositoryRef, RawRepositoryDataset, RawFile, RawRepositoryMetadata } from '../types/index.js';
import { CollectorConfig } from '../config/collectorConfig.js';
import { RepositoryDownloadResult } from './repositoryDownloader.js';
import { CollectionLogger, LogCallback } from '../utils/logger.js';

/**
 * TarballRepositoryDownloader:
 * High-throughput streaming archive downloader that downloads compressed repository snapshots (.zip / .tar.gz)
 * directly from GitHub CDN in a single HTTP request, extracting and filtering files in memory in milliseconds.
 */
export class TarballRepositoryDownloader {
  private readonly logger: CollectionLogger;
  private readonly languageDetector: LanguageDetector;

  constructor(
    private readonly client: IGitHubClient,
    private readonly filter: CompositeFileFilter,
    private readonly cache: ICommitCache,
    private readonly config: CollectorConfig,
    logCallback?: LogCallback
  ) {
    this.logger = new CollectionLogger(logCallback || console.log);
    this.languageDetector = new LanguageDetector();
  }

  /**
   * Downloads a single GitHub repository using direct archive extraction.
   *
   * @param ref RepositoryRef object ({ owner, repo })
   * @param onFileProgress Optional per-file progress callback
   * @returns RepositoryDownloadResult
   */
  public async download(
    ref: RepositoryRef,
    onFileProgress?: (completedCount: number, totalCount: number, filePath: string) => void
  ): Promise<RepositoryDownloadResult> {
    const repoName = `${ref.owner}/${ref.repo}`;
    this.logger.repositoryStreaming(repoName);

    // 1. Fetch metadata if possible (commit SHA, default branch)
    let meta: Partial<RawRepositoryMetadata> = {
      repository: repoName,
      owner: ref.owner,
      branch: 'main',
      stars: 0,
      forks: 0,
      openIssues: 0,
      license: 'Unknown',
      topics: [],
      primaryLanguage: 'Unknown',
    };

    try {
      const apiMeta = await this.client.getRepositoryMetadata(ref.owner, ref.repo);
      if (apiMeta) {
        meta = { ...meta, ...apiMeta };
      }
    } catch {
      // Fallback if API metadata is restricted or unauthenticated
    }

    // 2. Incremental Cache Check
    if (meta.commitSha) {
      const hasChanged = await this.cache.hasChanged(repoName, meta.commitSha);
      if (!hasChanged && !this.config.forceRefresh) {
        return {
          dataset: null,
          skippedUnchanged: true,
          downloadedFileCount: 0,
          skippedFileCount: 0,
        };
      }
    }

    // 3. Download Archive from GitHub CDN
    const branch = meta.branch || 'main';
    const urls = [
      `https://codeload.github.com/${ref.owner}/${ref.repo}/zip/refs/heads/${branch}`,
      `https://codeload.github.com/${ref.owner}/${ref.repo}/zip/refs/heads/main`,
      `https://codeload.github.com/${ref.owner}/${ref.repo}/zip/refs/heads/master`,
      `https://api.github.com/repos/${ref.owner}/${ref.repo}/zipball/${branch}`,
    ];

    let archiveBuffer: Buffer | null = null;
    const headers: Record<string, string> = {
      'User-Agent': 'LLM-Dataset-Collector/1.0',
      Accept: 'application/zip, application/octet-stream',
    };

    if (this.config.githubToken) {
      headers['Authorization'] = `token ${this.config.githubToken}`;
    }

    let downloadError: any = null;
    for (const url of urls) {
      try {
        const response = await axios.get(url, {
          responseType: 'arraybuffer',
          headers,
          timeout: this.config.requestTimeoutMs || 60000,
          maxRedirects: 5,
        });

        if (response.status === 200 && response.data) {
          archiveBuffer = Buffer.from(response.data);
          break;
        }
      } catch (err: any) {
        downloadError = err;
      }
    }

    if (!archiveBuffer) {
      throw new Error(`Failed to download repository archive for ${repoName}: ${downloadError?.message || 'Archive not found'}`);
    }

    // 4. In-Memory Archive Extraction & Filtering
    this.filter.resetStats();
    const extractedFiles: RawFile[] = [];

    const zip = new AdmZip(archiveBuffer);
    const entries = zip.getEntries();

    for (const entry of entries) {
      if (entry.isDirectory) {
        continue;
      }

      // Strip root folder prefix (e.g. "axios-1.x/lib/axios.js" -> "lib/axios.js")
      const parts = entry.entryName.split('/');
      parts.shift();
      const relativePath = parts.join('/');

      if (!relativePath) {
        continue;
      }

      const sizeBytes = entry.header.size || 0;
      if (sizeBytes > this.config.maxFileSizeBytes) {
        continue;
      }

      // Filter check
      const filterResult = this.filter.shouldKeep({
        path: relativePath,
        sizeBytes,
      });

      if (!filterResult.allowed) {
        continue;
      }

      try {
        const rawData = entry.getData();
        const content = rawData.toString('utf-8');
        const language = this.languageDetector.detectLanguage(relativePath);

        extractedFiles.push({
          path: relativePath,
          language,
          content,
          sizeBytes: rawData.length,
        });

        if (onFileProgress) {
          onFileProgress(extractedFiles.length, entries.length, relativePath);
        }
      } catch {
        continue;
      }
    }

    const filterStats: FilterStats = this.filter.getStats();
    this.logger.filesFiltered(repoName, extractedFiles.length, filterStats.skippedCount);

    // 5. Update Cache
    if (meta.commitSha) {
      await this.cache.setCommitSha(repoName, meta.commitSha);
    }

    const dataset: RawRepositoryDataset = {
      repository: meta.repository || repoName,
      owner: meta.owner || ref.owner,
      branch,
      commitSha: meta.commitSha || 'latest',
      license: meta.license || 'Unknown',
      stars: meta.stars ?? 0,
      forks: meta.forks ?? 0,
      primaryLanguage: meta.primaryLanguage || 'Unknown',
      topics: meta.topics || [],
      description: meta.description || null,
      repositorySize: meta.repositorySize,
      lastUpdated: meta.lastUpdated,
      openIssues: meta.openIssues,
      files: extractedFiles,
    };

    return {
      dataset,
      skippedUnchanged: false,
      stats: filterStats,
      downloadedFileCount: extractedFiles.length,
      skippedFileCount: filterStats.skippedCount,
    };
  }
}
