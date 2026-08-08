import pLimit from "p-limit";
import os from "node:os";
import { ExtractorConfigLoader } from "./config/extractorConfigLoader.js";
import { ExtractorConfigInput } from "./config/extractorConfig.js";
import { GitHubExtractorStorage } from "./storage/githubExtractorStorage.js";
import { GitHubExtractorWorkerPool } from "./workers/githubExtractorWorkerPool.js";
import { ExtractedRepoDataset } from "./types/index.js";

export type ExtractorProgressCallback = (message: string) => void;

/**
 * GitHubExtractor Master Orchestrator:
 * Reads raw GitHub repository JSON datasets, runs file/language/repo classifiers
 * across an 8-thread V8 worker pool, computes statistics, and exports normalized records to output/extracted/github/{owner}_{repo}.json.
 */
export class GitHubExtractor {
  private readonly configLoader: ExtractorConfigLoader;

  constructor(private readonly customStorage?: GitHubExtractorStorage) {
    this.configLoader = new ExtractorConfigLoader();
  }

  /**
   * Extracts raw GitHub datasets into structured normalized ExtractedRepoDataset JSON files.
   *
   * @param input ExtractorConfigInput or undefined
   * @param onProgress Logging callback
   * @returns Array of ExtractedRepoDataset objects
   */
  public async extract(
    input?: ExtractorConfigInput,
    onProgress?: ExtractorProgressCallback,
  ): Promise<ExtractedRepoDataset[]> {
    const config = this.configLoader.load(input);
    const storage = this.customStorage || new GitHubExtractorStorage(config);

    const log = (msg: string) => {
      if (onProgress) onProgress(msg);
      else console.log(msg);
    };

    const rawFiles = await storage.listRawDatasets();
    if (rawFiles.length === 0) {
      log(`No raw GitHub repository datasets found in "${config.inputDir}".`);
      return [];
    }

    const cpuCount = Math.min(os.cpus().length || 4, 8);
    const isSingleFileTest = rawFiles.length === 1;
    const fileConcurrency = isSingleFileTest
      ? 1
      : Math.min(cpuCount, rawFiles.length);

    log(`🔥 LAUNCHING STABLE GITHUB 8-WORKER ENGINE ACROSS ALL CPU CORES...`);
    const pool = new GitHubExtractorWorkerPool(cpuCount);

    const existingExtractedRepos = await storage.loadExtractedRepos();
    if (existingExtractedRepos.size > 0) {
      log(
        `  ℹ️ Found ${existingExtractedRepos.size.toLocaleString()} cached repositories on disk. Resuming...`,
      );
    }

    const datasets: ExtractedRepoDataset[] = [];
    let totalExtractedRepos = 0;
    let totalExtractedFiles = 0;
    let errorCount = 0;
    let taskIdCounter = 0;

    const fileLimit = pLimit(fileConcurrency);
    const fileTasks = rawFiles.map((filename) =>
      fileLimit(async () => {
        log("Loading repository...\n");

        // Optimized Concurrency per File: 256 tasks
        const repoLimit = pLimit(isSingleFileTest ? 512 : 256);
        let fileExtractedCount = 0;
        let skippedCount = 0;
        const repoTasks: Promise<void>[] = [];

        for await (const rawRepoItem of storage.streamPages(filename)) {
          repoTasks.push(
            repoLimit(async () => {
              try {
                let owner = rawRepoItem.owner;
                let repo = rawRepoItem.repo;

                if (!owner || !repo) {
                  if (
                    typeof rawRepoItem.repository === "string" &&
                    rawRepoItem.repository.includes("/")
                  ) {
                    const parts = rawRepoItem.repository.split("/");
                    owner = parts[0];
                    repo = parts[1];
                  }
                }

                if (!owner || !repo || !Array.isArray(rawRepoItem.files)) {
                  log(`[Skip] Invalid raw dataset schema in "${filename}".`);
                  return;
                }

                const repoSlug = `${owner}_${repo}`.toLowerCase();
                if (existingExtractedRepos.has(repoSlug)) {
                  skippedCount++;
                  return;
                }

                const taskId = ++taskIdCounter;
                const dataset = await pool.extractRepo({
                  id: taskId,
                  rawRepoItem,
                  filename,
                });
                if (!dataset) {
                  return;
                }

                const metadata = dataset.repository;
                const stats = dataset.statistics;
                log("Detected:\n");
                log(
                  `Languages:\n${metadata.languages.length > 0 ? metadata.languages.join("\n") : "Unknown"}\n`,
                );
                if (metadata.framework) {
                  log(`Framework:\n${metadata.framework}\n`);
                }
                log(`Source Files:\n${stats.sourceFiles}\n`);
                log(`Tests:\n${stats.testFiles}\n`);
                log(`Configs:\n${stats.configFiles}\n`);
                log(`Documentation:\n${stats.docFiles}\n`);

                await storage.saveExtractedDataset(dataset);
                if (datasets.length < 100) {
                  datasets.push(dataset);
                }
                totalExtractedRepos++;
                totalExtractedFiles += dataset.files.length;
                fileExtractedCount++;

                log(`Saved extracted repository.\n`);
              } catch (itemErr: any) {
                errorCount++;
                log(
                  `❌ [GitHubExtractor Error] Failed to extract repo in "${filename}": ${itemErr.message || String(itemErr)}`,
                );
              }
            }),
          );

          if (repoTasks.length >= 256) {
            await Promise.all(repoTasks.splice(0, repoTasks.length));
          }
        }

        if (repoTasks.length > 0) {
          await Promise.all(repoTasks);
        }

        log(
          `  ✅ Extracted ${fileExtractedCount.toLocaleString()} new repositories (${skippedCount.toLocaleString()} skipped from cache) from "${filename}".\n`,
        );
      }),
    );

    await Promise.all(fileTasks);
    await pool.close();

    log(`\n========================================`);
    log(`  GitHub Extraction Summary`);
    log(`========================================`);
    log(`  Raw Files Processed  : ${rawFiles.length}`);
    log(`  Extracted Repos      : ${totalExtractedRepos.toLocaleString()}`);
    log(`  Total Extracted Files: ${totalExtractedFiles.toLocaleString()}`);
    log(`  Total Errors         : ${errorCount}`);
    log(`========================================\n`);

    return datasets;
  }
}
