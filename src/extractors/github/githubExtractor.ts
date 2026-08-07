import pLimit from 'p-limit';
import os from 'node:os';
import { ExtractorConfigLoader } from './config/extractorConfigLoader.js';
import { ExtractorConfigInput } from './config/extractorConfig.js';
import { LanguageDetector } from './classification/languageDetector.js';
import { FileTypeClassifier } from './classification/fileTypeClassifier.js';
import { RepoClassifier } from './classification/repoClassifier.js';
import { GitHubExtractorStorage } from './storage/githubExtractorStorage.js';
import {
  ExtractedFile,
  ExtractedRepoDataset,
  RepoStatistics,
} from './types/index.js';

export type ExtractorProgressCallback = (message: string) => void;

/**
 * GitHubExtractor Master Orchestrator:
 * Reads raw GitHub repository JSON datasets, runs file/language/repo classifiers,
 * computes category statistics, and exports normalized records to output/extracted/github/{owner}_{repo}.json.
 */
export class GitHubExtractor {
  private readonly configLoader: ExtractorConfigLoader;
  private readonly languageDetector: LanguageDetector;
  private readonly fileTypeClassifier: FileTypeClassifier;
  private readonly repoClassifier: RepoClassifier;

  constructor(
    private readonly customStorage?: GitHubExtractorStorage
  ) {
    this.configLoader = new ExtractorConfigLoader();
    this.languageDetector = new LanguageDetector();
    this.fileTypeClassifier = new FileTypeClassifier();
    this.repoClassifier = new RepoClassifier();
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
    onProgress?: ExtractorProgressCallback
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

    const cpuCount = os.cpus().length || 4;
    const isSingleFileTest = rawFiles.length === 1;
    const fileConcurrency = isSingleFileTest ? 1 : Math.min(cpuCount, rawFiles.length);

    log(`🚀 Launching GitHub High-Throughput Extractor across ${fileConcurrency} CPU threads...`);

    const existingExtractedRepos = await storage.loadExtractedRepos();
    if (existingExtractedRepos.size > 0) {
      log(`  ℹ️ Found ${existingExtractedRepos.size.toLocaleString()} cached repositories on disk. Resuming...`);
    }

    const datasets: ExtractedRepoDataset[] = [];
    let totalExtractedRepos = 0;
    let totalExtractedFiles = 0;
    let errorCount = 0;

    const fileLimit = pLimit(fileConcurrency);
    const fileTasks = rawFiles.map((filename) =>
      fileLimit(async () => {
        log('Loading repository...\n');

        // Maximum hardware saturation: 512 concurrent repository extractions per file
        const repoLimit = pLimit(isSingleFileTest ? 512 : 128);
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
                  if (typeof rawRepoItem.repository === 'string' && rawRepoItem.repository.includes('/')) {
                    const parts = rawRepoItem.repository.split('/');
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

                const extractedFiles: ExtractedFile[] = [];
                let totalSizeBytes = 0;

                const stats: RepoStatistics = {
                  totalFiles: 0,
                  sourceFiles: 0,
                  testFiles: 0,
                  configFiles: 0,
                  docFiles: 0,
                  exampleFiles: 0,
                  scriptFiles: 0,
                  assetFiles: 0,
                  generatedFiles: 0,
                  binaryFiles: 0,
                  unknownFiles: 0,
                  totalSizeBytes: 0,
                };

                for (const file of rawRepoItem.files) {
                  const filePath: string = file.path || file.name || '';
                  const rawContent: string = file.content || '';
                  const size: number = file.size || file.sizeBytes || Buffer.byteLength(rawContent, 'utf-8');

                  const language = this.languageDetector.detectLanguage(filePath);
                  const fileType = this.fileTypeClassifier.classify(filePath);
                  const extension = filePath.includes('.') ? `.${filePath.split('.').pop()}` : '';

                  extractedFiles.push({
                    path: filePath,
                    language,
                    extension,
                    type: fileType,
                    size,
                    content: rawContent,
                  });

                  totalSizeBytes += size;
                  stats.totalFiles++;

                  switch (fileType) {
                    case 'source':
                      stats.sourceFiles++;
                      break;
                    case 'test':
                      stats.testFiles++;
                      break;
                    case 'configuration':
                      stats.configFiles++;
                      break;
                    case 'documentation':
                      stats.docFiles++;
                      break;
                    case 'example':
                      stats.exampleFiles++;
                      break;
                    case 'script':
                      stats.scriptFiles++;
                      break;
                    case 'asset':
                      stats.assetFiles++;
                      break;
                    case 'generated':
                      stats.generatedFiles++;
                      break;
                    case 'binary':
                      stats.binaryFiles++;
                      break;
                    default:
                      stats.unknownFiles++;
                      break;
                  }
                }

                stats.totalSizeBytes = totalSizeBytes;
                const metadata = this.repoClassifier.classify(owner, repo, extractedFiles);

                log('Detected:\n');
                log(`Languages:\n${metadata.languages.length > 0 ? metadata.languages.join('\n') : 'Unknown'}\n`);
                if (metadata.framework) {
                  log(`Framework:\n${metadata.framework}\n`);
                }
                log(`Source Files:\n${stats.sourceFiles}\n`);
                log(`Tests:\n${stats.testFiles}\n`);
                log(`Configs:\n${stats.configFiles}\n`);
                log(`Documentation:\n${stats.docFiles}\n`);

                const dataset: ExtractedRepoDataset = {
                  repository: metadata,
                  statistics: stats,
                  files: extractedFiles,
                  extractedAt: new Date().toISOString(),
                };

                await storage.saveExtractedDataset(dataset);
                if (datasets.length < 100) {
                  datasets.push(dataset);
                }
                totalExtractedRepos++;
                totalExtractedFiles += extractedFiles.length;
                fileExtractedCount++;

                log(`Saved extracted repository.\n`);
              } catch (itemErr: any) {
                errorCount++;
                log(`❌ [GitHubExtractor Error] Failed to extract repo in "${filename}": ${itemErr.message || String(itemErr)}`);
              }
            })
          );

          if (repoTasks.length >= 5000) {
            await Promise.all(repoTasks.splice(0, repoTasks.length));
          }
        }

        if (repoTasks.length > 0) {
          await Promise.all(repoTasks);
        }

        log(`  ✅ Extracted ${fileExtractedCount.toLocaleString()} new repositories (${skippedCount.toLocaleString()} skipped from cache) from "${filename}".\n`);
      })
    );

    await Promise.all(fileTasks);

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
