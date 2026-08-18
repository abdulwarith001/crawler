import fs from 'node:fs';
import path from 'node:path';
import axios from 'axios';
import type { GitHubDiscoveryConfig, RepositoryCandidate } from '../types/index.js';

export class GitHubSearchDiscovery {
  private config: GitHubDiscoveryConfig;
  private token?: string;

  constructor(config: GitHubDiscoveryConfig, token?: string) {
    this.config = config;
    let foundToken = token || process.env.GITHUB_TOKEN || process.env.GH_TOKEN;

    if (!foundToken) {
      try {
        const envPath = path.resolve(process.cwd(), '.env');
        if (fs.existsSync(envPath)) {
          const raw = fs.readFileSync(envPath, 'utf-8');
          for (const line of raw.split('\n')) {
            const trimmed = line.trim();
            if (trimmed && !trimmed.startsWith('#') && trimmed.includes('=')) {
              const [k, ...v] = trimmed.split('=');
              if (k.trim() === 'GITHUB_TOKEN' || k.trim() === 'GH_TOKEN') {
                foundToken = v.join('=').trim().replace(/^["']|["']$/g, '');
                break;
              }
            }
          }
        }
      } catch {
        // ignore
      }
    }

    this.token = foundToken;
  }

  /**
   * Searches GitHub Repositories API across multiple languages and returns candidate repositories.
   */
  public async discoverCandidates(
    log: (msg: string) => void = console.log
  ): Promise<RepositoryCandidate[]> {
    const candidates: RepositoryCandidate[] = [];
    const languages = Object.keys(this.config.minStarsPerLanguage);

    if (this.token) {
      log('[GITHUB DISCOVERY] 🔑 Authenticated with GitHub Token (30 requests/min, 5,000 req/hr enabled).');
    } else {
      log('[GITHUB DISCOVERY Warning] Running unauthenticated. Token recommended for high throughput.');
    }

    for (const language of languages) {
      const minStars = this.config.minStarsPerLanguage[language] || 50;
      log(`[GITHUB DISCOVERY] 🔍 Searching repositories for language: ${language} (stars: >${minStars})...`);

      for (let page = 1; page <= this.config.maxPagesPerQuery; page++) {
        try {
          const query = `language:${encodeURIComponent(language)} stars:>${minStars} fork:false archived:false`;
          const url = `https://api.github.com/search/repositories?q=${query}&sort=stars&order=desc&per_page=30&page=${page}`;

          const headers: Record<string, string> = {
            Accept: 'application/vnd.github.v3+json',
            'User-Agent': 'LLM-Repository-Discovery-Engine/1.0',
          };

          if (this.token) {
            headers['Authorization'] = this.token.startsWith('Bearer ') || this.token.startsWith('token ')
              ? this.token
              : `Bearer ${this.token}`;
          }

          const response = await axios.get(url, { headers, timeout: 15000 });
          const items = response.data?.items || [];

          if (items.length === 0) {
            break;
          }

          for (const item of items) {
            candidates.push({
              repository: item.full_name,
              owner: item.owner?.login || item.full_name.split('/')[0],
              name: item.name,
              description: item.description || '',
              language: item.language || language,
              stars: item.stargazers_count || 0,
              forks: item.forks_count || 0,
              isFork: Boolean(item.fork),
              isArchived: Boolean(item.archived),
              license: item.license?.spdx_id || item.license?.name || 'Unknown',
              topics: item.topics || [],
              updatedAt: item.updated_at,
              createdAt: item.created_at,
              sizeKb: item.size || 0,
              score: 0,
              estimatedCodeTokens: Math.max(1000, Math.round((item.size || 100) * 200)),
            });
          }

          // Respect GitHub 30 requests/minute Search API quota (2.1s delay = 28 req/min = 0 rate limits)
          const delayMs = this.token ? 2100 : 6000;
          await new Promise((r) => setTimeout(r, delayMs));
        } catch (err: any) {
          if (err.response?.status === 403 || err.response?.status === 429) {
            log(`[GITHUB DISCOVERY Warning] Rate limited on ${language} (page ${page}). Waiting 60s for quota reset...`);
            await new Promise((r) => setTimeout(r, 60000));
            // Retry the same page after reset
            page--;
            continue;
          } else {
            log(`[GITHUB DISCOVERY Warning] Search query failed for ${language}: ${err.message}`);
            break;
          }
        }
      }
    }

    return candidates;
  }
}
