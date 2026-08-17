import fs from 'fs/promises';
import path from 'path';
import type { RepositoryCandidate } from '../types/index.js';

export class BigQueryDiscovery {
  /**
   * Imports candidate repositories from a local BigQuery or external metadata JSONL/CSV file.
   */
  public static async importManifest(filePath: string): Promise<RepositoryCandidate[]> {
    try {
      const content = await fs.readFile(path.resolve(filePath), 'utf-8');
      const lines = content.split('\n').filter((l) => l.trim().length > 0);
      const candidates: RepositoryCandidate[] = [];

      for (const line of lines) {
        try {
          const item = JSON.parse(line);
          const repo = item.repo || item.repository || item.full_name;
          if (!repo || typeof repo !== 'string' || !repo.includes('/')) continue;

          const [owner, name] = repo.split('/');
          candidates.push({
            repository: repo,
            owner: item.owner || owner,
            name: item.name || name,
            description: item.description || '',
            language: item.language || item.primary_language || 'Unknown',
            stars: Number(item.stars || item.stargazers_count || 0),
            forks: Number(item.forks || item.forks_count || 0),
            isFork: Boolean(item.is_fork || item.fork),
            isArchived: Boolean(item.is_archived || item.archived),
            license: item.license || 'Unknown',
            topics: Array.isArray(item.topics) ? item.topics : [],
            updatedAt: item.updated_at || item.updatedAt,
            createdAt: item.created_at || item.createdAt,
            sizeKb: Number(item.size_kb || item.size || 0),
            score: 0,
            estimatedCodeTokens: Number(item.estimated_tokens || item.estimatedCodeTokens || 100000),
          });
        } catch {
          continue;
        }
      }

      return candidates;
    } catch {
      return [];
    }
  }
}
