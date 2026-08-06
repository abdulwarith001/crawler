import { describe, it, expect, vi } from 'vitest';
import { IGitHubClient, GitTreeResponse } from '../../src/plugins/github/client/githubClientInterface.js';
import { RawRepositoryMetadata } from '../../src/plugins/github/types/index.js';

/**
 * Mock implementation of IGitHubClient for unit testing downstream components.
 */
export class MockGitHubClient implements IGitHubClient {
  public metadataMap = new Map<string, RawRepositoryMetadata>();
  public treeMap = new Map<string, GitTreeResponse>();
  public fileContentMap = new Map<string, string>();

  async getRepositoryMetadata(owner: string, repo: string): Promise<RawRepositoryMetadata> {
    const key = `${owner}/${repo}`;
    const meta = this.metadataMap.get(key);
    if (!meta) {
      return {
        repository: key,
        owner,
        branch: 'main',
        commitSha: 'mock_commit_sha_123',
        license: 'MIT',
        stars: 100,
        forks: 20,
        primaryLanguage: 'TypeScript',
        topics: ['react', 'ui'],
        description: 'Mock repository for testing',
      };
    }
    return meta;
  }

  async getGitTree(owner: string, repo: string, treeSha: string): Promise<GitTreeResponse> {
    const key = `${owner}/${repo}/${treeSha}`;
    return this.treeMap.get(key) || {
      sha: treeSha,
      tree: [
        { path: 'src/index.ts', mode: '100644', type: 'blob', sha: 'sha_1', size: 150, url: 'http://...' },
        { path: 'package.json', mode: '100644', type: 'blob', sha: 'sha_2', size: 500, url: 'http://...' },
        { path: 'node_modules/lib.js', mode: '100644', type: 'blob', sha: 'sha_3', size: 200, url: 'http://...' },
      ],
      truncated: false,
    };
  }

  async getFileContent(owner: string, repo: string, path: string): Promise<string> {
    const key = `${owner}/${repo}/${path}`;
    return this.fileContentMap.get(key) || `// Mock content for ${path}`;
  }
}

describe('MockGitHubClient', () => {
  it('should return mock repository metadata', async () => {
    const client = new MockGitHubClient();
    const meta = await client.getRepositoryMetadata('facebook', 'react');

    expect(meta.repository).toBe('facebook/react');
    expect(meta.branch).toBe('main');
    expect(meta.commitSha).toBe('mock_commit_sha_123');
    expect(meta.license).toBe('MIT');
  });

  it('should return mock git tree items', async () => {
    const client = new MockGitHubClient();
    const tree = await client.getGitTree('facebook', 'react', 'main');

    expect(tree.tree).toHaveLength(3);
    expect(tree.tree[0].path).toBe('src/index.ts');
  });

  it('should return mock file content', async () => {
    const client = new MockGitHubClient();
    const content = await client.getFileContent('facebook', 'react', 'src/index.ts');

    expect(content).toContain('src/index.ts');
  });
});
