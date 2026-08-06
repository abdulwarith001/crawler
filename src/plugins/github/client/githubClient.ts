import http from 'node:http';
import https from 'node:https';
import axios, { AxiosInstance, AxiosError } from 'axios';
import { IGitHubClient, GitTreeResponse } from './githubClientInterface.js';
import { RawRepositoryMetadata } from '../types/index.js';
import { CollectorConfig } from '../config/collectorConfig.js';

export class GitHubApiError extends Error {
  constructor(message: string, public readonly status?: number) {
    super(`[GitHubClient] ${message}`);
    this.name = 'GitHubApiError';
  }
}

/**
 * GitHubClient Responsibility:
 * Communicate with the GitHub REST API (v3) using Axios, handling authentication,
 * rate limit responses, exponential backoff retries, and raw content decoding.
 */
export class GitHubClient implements IGitHubClient {
  private readonly http: AxiosInstance;
  private readonly retryCount: number;

  constructor(config: CollectorConfig) {
    this.retryCount = config.retryCount;

    const headers: Record<string, string> = {
      Accept: 'application/vnd.github.v3+json',
      'User-Agent': 'GitHub-Repository-Collector/1.0',
    };

    if (config.githubToken) {
      headers.Authorization = `Bearer ${config.githubToken}`;
    }

    const httpAgent = new http.Agent({ keepAlive: true, maxSockets: 50 });
    const httpsAgent = new https.Agent({ keepAlive: true, maxSockets: 50 });

    this.http = axios.create({
      baseURL: 'https://api.github.com',
      headers,
      timeout: config.requestTimeoutMs,
      httpAgent,
      httpsAgent,
    });
  }

  public async getRepositoryMetadata(owner: string, repo: string): Promise<RawRepositoryMetadata> {
    const repoData = await this.executeWithRetry(() =>
      this.http.get(`/repos/${owner}/${repo}`)
    );

    const defaultBranch = repoData.data.default_branch || 'main';

    // Fetch commit SHA for the default branch
    let commitSha = defaultBranch;
    try {
      const commitData = await this.executeWithRetry(() =>
        this.http.get(`/repos/${owner}/${repo}/commits/${defaultBranch}`)
      );
      commitSha = commitData.data.sha;
    } catch {
      // Fallback if commits endpoint fails
    }

    return {
      repository: `${owner}/${repo}`,
      owner,
      branch: defaultBranch,
      commitSha,
      license: repoData.data.license?.spdx_id || repoData.data.license?.name || null,
      stars: repoData.data.stargazers_count || 0,
      forks: repoData.data.forks_count || 0,
      primaryLanguage: repoData.data.language || null,
      topics: repoData.data.topics || [],
      description: repoData.data.description || null,
    };
  }

  public async getGitTree(
    owner: string,
    repo: string,
    treeSha: string,
    recursive = true
  ): Promise<GitTreeResponse> {
    const url = `/repos/${owner}/${repo}/git/trees/${treeSha}${recursive ? '?recursive=1' : ''}`;
    const response = await this.executeWithRetry(() => this.http.get(url));

    return {
      sha: response.data.sha,
      tree: response.data.tree || [],
      truncated: response.data.truncated || false,
    };
  }

  public async getFileContent(
    owner: string,
    repo: string,
    path: string,
    ref?: string
  ): Promise<string> {
    const query = ref ? `?ref=${encodeURIComponent(ref)}` : '';
    const url = `/repos/${owner}/${repo}/contents/${encodeURIComponent(path)}${query}`;

    // Request raw content format
    const response = await this.executeWithRetry(() =>
      this.http.get(url, {
        headers: { Accept: 'application/vnd.github.raw+json' },
        transformResponse: [(data) => data], // Keep raw string
      })
    );

    if (typeof response.data === 'string') {
      return response.data;
    }

    if (typeof response.data === 'object' && response.data !== null) {
      if (response.data.encoding === 'base64' && response.data.content) {
        return Buffer.from(response.data.content, 'base64').toString('utf-8');
      }
    }

    return String(response.data || '');
  }

  /**
   * Resilient HTTP execution with exponential backoff retries.
   */
  private async executeWithRetry<T>(fn: () => Promise<T>, attemptsLeft = this.retryCount): Promise<T> {
    try {
      return await fn();
    } catch (err) {
      const axiosErr = err as AxiosError;
      const status = axiosErr.response?.status;

      if (attemptsLeft > 0 && this.isRetryableError(axiosErr)) {
        const backoffMs = Math.pow(2, this.retryCount - attemptsLeft + 1) * 500;
        await new Promise((res) => setTimeout(res, backoffMs));
        return this.executeWithRetry(fn, attemptsLeft - 1);
      }

      const message = axiosErr.response?.data && typeof axiosErr.response.data === 'object'
        ? (axiosErr.response.data as { message?: string }).message || axiosErr.message
        : axiosErr.message;

      throw new GitHubApiError(`API Request failed (${status || 'Network Error'}): ${message}`, status);
    }
  }

  private isRetryableError(err: AxiosError): boolean {
    if (!err.response) return true; // Network failure
    const status = err.response.status;
    return status === 403 || status === 429 || (status >= 500 && status < 600);
  }
}
