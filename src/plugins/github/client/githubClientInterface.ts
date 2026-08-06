import { RawRepositoryMetadata } from '../types/index.js';

export interface GitTreeEntry {
  path: string;
  mode: string;
  type: 'blob' | 'tree';
  sha: string;
  size?: number;
  url: string;
}

export interface GitTreeResponse {
  sha: string;
  tree: GitTreeEntry[];
  truncated?: boolean;
}

export interface IGitHubClient {
  /**
   * Fetches metadata for a given GitHub repository.
   */
  getRepositoryMetadata(owner: string, repo: string): Promise<RawRepositoryMetadata>;

  /**
   * Fetches the Git Tree index (file hierarchy) for a repository at a given tree/branch SHA.
   */
  getGitTree(owner: string, repo: string, treeSha: string, recursive?: boolean): Promise<GitTreeResponse>;

  /**
   * Fetches raw source code contents of a file.
   */
  getFileContent(owner: string, repo: string, path: string, ref?: string): Promise<string>;
}
