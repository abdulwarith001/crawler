import pLimit from 'p-limit';
import { IGitHubClient, GitTreeEntry } from '../client/githubClientInterface.js';
import { LanguageDetector } from '../filters/languageDetector.js';
import { RawFile } from '../types/index.js';

/**
 * FileDownloader Responsibility:
 * Downloads raw file contents concurrently from GitHub API using p-limit for concurrency control,
 * attaching detected programming language metadata.
 */
export class FileDownloader {
  private readonly languageDetector: LanguageDetector;

  constructor(
    private readonly client: IGitHubClient,
    private readonly concurrency: number = 5
  ) {
    this.languageDetector = new LanguageDetector();
  }

  /**
   * Downloads contents for an array of GitTreeEntry items concurrently.
   *
   * @param owner Repository owner
   * @param repo Repository name
   * @param entries Filtered tree entries
   * @param commitSha Optional commit SHA ref
   * @returns Array of RawFile objects
   */
  public async downloadFiles(
    owner: string,
    repo: string,
    entries: GitTreeEntry[],
    commitSha?: string,
    onFileProgress?: (completedCount: number, totalCount: number, filePath: string) => void
  ): Promise<RawFile[]> {
    const limit = pLimit(this.concurrency);
    const totalCount = entries.length;
    let completedCount = 0;

    const downloadPromises = entries.map((entry) =>
      limit(async (): Promise<RawFile | null> => {
        try {
          const content = await this.client.getFileContent(owner, repo, entry.path, commitSha);
          const language = this.languageDetector.detectLanguage(entry.path);

          completedCount++;
          if (onFileProgress) {
            onFileProgress(completedCount, totalCount, entry.path);
          }

          return {
            path: entry.path,
            language,
            content,
            sizeBytes: entry.size ?? Buffer.byteLength(content, 'utf-8'),
          };
        } catch (err) {
          completedCount++;
          console.warn(`[FileDownloader Warning] Failed to download file "${entry.path}" from ${owner}/${repo}:`, err);
          return null;
        }
      })
    );

    const results = await Promise.all(downloadPromises);
    return results.filter((file): file is RawFile => file !== null);
  }
}
