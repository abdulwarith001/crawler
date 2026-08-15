import axios, { AxiosInstance, AxiosError } from 'axios';
import { CollectorConfig } from '../config/collectorConfig.js';
import { IGitHubClient, GitTreeResponse } from './githubClientInterface.js';
import { RawRepositoryMetadata } from '../types/index.js';

export class GitHubApiError extends Error {
  constructor(message: string, public readonly status?: number) {
    super(`[GitHubClient] ${message}`);
    this.name = 'GitHubApiError';
  }
}

export class GitHubClient implements IGitHubClient {
  private readonly client: AxiosInstance;
  private readonly retryCount: number;

  constructor(config: CollectorConfig) {
    this.retryCount = config.retryCount ?? 3;

    const headers: Record<string, string> = {
      Accept: 'application/vnd.github.v3+json',
      'User-Agent': 'AI-DataLoader-Crawler/1.0',
    };

    if (config.githubToken) {
      const rawToken = config.githubToken.trim();
      if (rawToken && rawToken !== 'undefined') {
        const authHeader = rawToken.startsWith('Bearer ') || rawToken.startsWith('token ')
          ? rawToken
          : `Bearer ${rawToken}`;
        headers.Authorization = authHeader;
      }
    }

    this.client = axios.create({
      baseURL: 'https://api.github.com',
      timeout: config.requestTimeoutMs ?? 10000,
      headers,
    });
  }

  public async getRepositoryMetadata(owner: string, repo: string): Promise<RawRepositoryMetadata> {
    return this.executeWithRetry(async () => {
      const repoRes = await this.client.get(`/repos/${owner}/${repo}`);
      const defaultBranch = repoRes.data.default_branch || 'main';

      const refRes = await this.client.get(`/repos/${owner}/${repo}/commits/${defaultBranch}`);
      const commitSha = refRes.data.sha;

      return {
        repository: `${owner}/${repo}`,
        owner,
        branch: defaultBranch,
        commitSha,
        license: repoRes.data.license?.spdx_id || 'Unknown',
        stars: repoRes.data.stargazers_count ?? 0,
        forks: repoRes.data.forks_count ?? 0,
        primaryLanguage: repoRes.data.language || 'Unknown',
        topics: repoRes.data.topics || [],
        description: repoRes.data.description || null,
        repositorySize: repoRes.data.size ?? undefined,
        lastUpdated: repoRes.data.updated_at ?? undefined,
        openIssues: repoRes.data.open_issues_count ?? undefined,
      };
    });
  }

  public async getGitTree(owner: string, repo: string, commitSha: string): Promise<GitTreeResponse> {
    return this.executeWithRetry(async () => {
      const res = await this.client.get(`/repos/${owner}/${repo}/git/trees/${commitSha}?recursive=1`);
      return {
        sha: res.data.sha,
        tree: res.data.tree || [],
        truncated: Boolean(res.data.truncated),
      };
    });
  }

  public async getFileContent(owner: string, repo: string, filePath: string, commitSha?: string): Promise<string> {
    const ref = commitSha ? `?ref=${commitSha}` : '';
    const encodedPath = filePath.split('/').map(encodeURIComponent).join('/');

    const response = await this.executeWithRetry(async () => {
      return await this.client.get(`/repos/${owner}/${repo}/contents/${encodedPath}${ref}`, {
        headers: {
          Accept: 'application/vnd.github.v3.raw',
        },
        responseType: 'text',
      });
    });

    return String(response.data || '');
  }

  public async getClosedIssues(owner: string, repo: string, perPage: number = 50): Promise<any[]> {
    return this.executeWithRetry(async () => {
      const res = await this.client.get(`/repos/${owner}/${repo}/issues`, {
        params: {
          state: 'closed',
          sort: 'comments',
          direction: 'desc',
          per_page: Math.min(perPage, 100),
        },
      });
      return res.data || [];
    });
  }

  public async getIssueComments(owner: string, repo: string, issueNumber: number): Promise<any[]> {
    return this.executeWithRetry(async () => {
      const res = await this.client.get(`/repos/${owner}/${repo}/issues/${issueNumber}/comments`, {
        params: { per_page: 30 },
      });
      return res.data || [];
    });
  }

  private async executeWithRetry<T>(fn: () => Promise<T>, attemptsLeft = this.retryCount): Promise<T> {
    try {
      return await fn();
    } catch (err) {
      const axiosErr = err as AxiosError;
      const status = axiosErr.response?.status;

      if (status === 401 && this.client.defaults.headers['Authorization']) {
        console.warn(`[GitHubClient] Provided GITHUB_TOKEN in .env is invalid/expired (401). Retrying request unauthenticated...`);
        delete this.client.defaults.headers['Authorization'];
        return this.executeWithRetry(fn, attemptsLeft);
      }

      if (attemptsLeft > 0 && this.isRetryableError(axiosErr)) {
        let backoffMs = Math.pow(2, this.retryCount - attemptsLeft + 1) * 1000;

        // Check GitHub rate limit reset headers
        const rateResetHeader = axiosErr.response?.headers['x-ratelimit-reset'];
        const remainingHeader = axiosErr.response?.headers['x-ratelimit-remaining'];

        if ((status === 403 || status === 429) && rateResetHeader && remainingHeader === '0') {
          const resetTimeMs = parseInt(String(rateResetHeader), 10) * 1000;
          const waitTimeMs = Math.max(1000, resetTimeMs - Date.now() + 1000);
          if (waitTimeMs > 10000) {
            const resetInSec = Math.round(waitTimeMs / 1000);
            throw new GitHubApiError(
              `Rate limit exhausted (0 remaining). Reset in ${resetInSec}s.`,
              status
            );
          }
          backoffMs = Math.min(waitTimeMs, 30000);
          console.warn(`[GitHub Rate Limit] Waiting ${Math.round(backoffMs / 1000)}s for rate limit reset...`);
        }

        await new Promise((res) => setTimeout(res, backoffMs));
        return this.executeWithRetry(fn, attemptsLeft - 1);
      }

      const message =
        axiosErr.response?.data && typeof axiosErr.response.data === 'object'
          ? (axiosErr.response.data as { message?: string }).message || axiosErr.message
          : axiosErr.message;

      throw new GitHubApiError(`API Request failed (${status || 'Network Error'}): ${message}`, status);
    }
  }

  private isRetryableError(err: AxiosError): boolean {
    if (!err.response) return true;
    const status = err.response.status;
    return status === 403 || status === 429 || (status >= 500 && status < 600);
  }
}
