export interface ICommitCache {
  /**
   * Returns the cached commit SHA for a repository, or null if not cached.
   */
  getCommitSha(repository: string): Promise<string | null>;

  /**
   * Saves the latest commit SHA for a repository after successful collection.
   */
  setCommitSha(repository: string, commitSha: string): Promise<void>;

  /**
   * Evaluates if the repository commit SHA has changed since the last collection.
   * Returns true if repository is new or has a different commit SHA.
   */
  hasChanged(repository: string, latestSha: string): Promise<boolean>;

  /**
   * Clears all cached commit records.
   */
  clear(): Promise<void>;
}
