import fs from 'fs/promises';
import path from 'path';
import type { GitHubDiscoveryConfig, RepositoryCandidate } from '../types/index.js';

export class RepositoryManifest {
  private config: GitHubDiscoveryConfig;

  constructor(config: GitHubDiscoveryConfig) {
    this.config = config;
  }

  /**
   * Writes candidates.jsonl, selected.jsonl, and rejected.jsonl.
   */
  public async writeManifests(
    allCandidates: RepositoryCandidate[],
    selected: RepositoryCandidate[],
    rejected: RepositoryCandidate[]
  ): Promise<{
    candidatesPath: string;
    selectedPath: string;
    rejectedPath: string;
  }> {
    await fs.mkdir(this.config.outputDir, { recursive: true });

    const candidatesPath = path.join(this.config.outputDir, 'candidates.jsonl');
    const selectedPath = path.join(this.config.outputDir, 'selected.jsonl');
    const rejectedPath = path.join(this.config.outputDir, 'rejected.jsonl');

    await fs.writeFile(
      candidatesPath,
      allCandidates.map((c) => JSON.stringify(c)).join('\n') + '\n',
      'utf-8'
    );

    await fs.writeFile(
      selectedPath,
      selected.map((c) => JSON.stringify(c)).join('\n') + '\n',
      'utf-8'
    );

    await fs.writeFile(
      rejectedPath,
      rejected.map((c) => JSON.stringify(c)).join('\n') + '\n',
      'utf-8'
    );

    return { candidatesPath, selectedPath, rejectedPath };
  }

  /**
   * Reads selected.jsonl if present.
   */
  public async readSelected(): Promise<RepositoryCandidate[]> {
    try {
      const selectedPath = path.join(this.config.outputDir, 'selected.jsonl');
      const content = await fs.readFile(selectedPath, 'utf-8');
      return content
        .split('\n')
        .filter((l) => l.trim().length > 0)
        .map((l) => JSON.parse(l));
    } catch {
      return [];
    }
  }
}
