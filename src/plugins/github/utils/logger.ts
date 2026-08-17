/**
 * CollectionLogger Responsibility:
 * Structured progress logging for the GitHub collection pipeline.
 * Wraps the existing ProgressCallback interface so external behaviour doesn't change.
 */

export type LogCallback = (message: string) => void;

export interface CollectionSummary {
  totalRepositories: number;
  processedRepositories: number;
  skippedRepositories: number;
  failedRepositories: number;
  totalFiles: number;
  skippedFiles: number;
  outputEntries: number;
  elapsedMs: number;
}

export class CollectionLogger {
  constructor(private readonly log: LogCallback) {}

  repositoryCloning(name: string): void {
    this.log(`[Clone] Cloning repository: ${name}...`);
  }

  repositoryCloned(name: string): void {
    this.log(`[Clone] Repository cloned: ${name}`);
  }

  repositoryStreaming(name: string): void {
    this.log(`[Tarball] Streaming repository archive: ${name}...`);
  }

  repositoryStreamed(name: string): void {
    this.log(`[Tarball] Repository archive streamed: ${name}`);
  }

  repositoryUpdating(name: string): void {
    this.log(`[Update] Updating repository: ${name}...`);
  }

  repositoryUpdated(name: string): void {
    this.log(`[Update] Repository updated: ${name}`);
  }

  repositorySkipped(name: string, reason: string): void {
    this.log(`[Skip] Repository skipped: ${name} (${reason})`);
  }

  repositoryFailed(name: string, error: string): void {
    this.log(`[Error] Repository failed: ${name} — ${error}`);
  }

  filesScanned(repoName: string, count: number): void {
    this.log(`[Scan] ${repoName}: ${count} files discovered`);
  }

  filesFiltered(repoName: string, accepted: number, skipped: number): void {
    this.log(`[Filter] ${repoName}: ${accepted} accepted, ${skipped} skipped`);
  }

  filesProcessed(repoName: string, count: number): void {
    this.log(`[Read] ${repoName}: ${count} files processed`);
  }

  repositoryWriting(repoName: string, count: number): void {
    this.log(`[Write] ${repoName}: Saved ${count} records`);
  }

  repositoryCleaning(repoName: string): void {
    this.log(`[Cleanup] ${repoName}: Removing cloned repository...`);
  }

  repositoryCleaned(repoName: string): void {
    this.log(`[Cleanup] ${repoName}: Done`);
  }

  collectionSummary(stats: CollectionSummary): void {
    const elapsedSec = (stats.elapsedMs / 1000).toFixed(2);
    const speed = stats.totalFiles > 0
      ? (stats.totalFiles / (stats.elapsedMs / 1000)).toFixed(1)
      : '0';

    this.log(`\n========================================`);
    this.log(`  Collection Summary`);
    this.log(`========================================`);
    this.log(`  Total repositories : ${stats.totalRepositories}`);
    this.log(`  Processed          : ${stats.processedRepositories}`);
    this.log(`  Skipped            : ${stats.skippedRepositories}`);
    this.log(`  Failed             : ${stats.failedRepositories}`);
    this.log(`  Total files        : ${stats.totalFiles}`);
    this.log(`  Skipped files      : ${stats.skippedFiles}`);
    this.log(`  Output entries     : ${stats.outputEntries}`);
    this.log(`  Elapsed time       : ${elapsedSec}s`);
    this.log(`  Processing speed   : ${speed} files/s`);
    this.log(`========================================\n`);
  }
}
