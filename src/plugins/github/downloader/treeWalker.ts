import { IGitHubClient, GitTreeEntry } from '../client/githubClientInterface.js';
import { CompositeFileFilter, FilterStats } from '../filters/compositeFilter.js';

export interface TreeWalkResult {
  accepted: GitTreeEntry[];
  stats: FilterStats;
}

/**
 * TreeWalker Responsibility:
 * Traverses the Git Tree of a repository, applying composite file filters
 * to identify valid source code files before network content downloads.
 */
export class TreeWalker {
  constructor(
    private readonly client: IGitHubClient,
    private readonly filter: CompositeFileFilter
  ) {}

  /**
   * Fetches the Git Tree index and filters entries.
   *
   * @param owner Repository owner
   * @param repo Repository name
   * @param treeSha Commit or branch SHA
   * @returns TreeWalkResult containing accepted entries and filtering stats
   */
  public async walk(owner: string, repo: string, treeSha: string): Promise<TreeWalkResult> {
    this.filter.resetStats();

    const treeResponse = await this.client.getGitTree(owner, repo, treeSha, true);
    const accepted: GitTreeEntry[] = [];

    for (const entry of treeResponse.tree) {
      // Ignore directory nodes (type !== 'blob')
      if (entry.type !== 'blob') continue;

      const keepResult = this.filter.shouldKeep({
        path: entry.path,
        sizeBytes: entry.size,
      });

      if (keepResult.allowed) {
        accepted.push(entry);
      }
    }

    return {
      accepted,
      stats: this.filter.getStats(),
    };
  }
}
