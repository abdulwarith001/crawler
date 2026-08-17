import { describe, it, expect } from 'vitest';
import { RepositoryRanker } from '../../../../src/plugins/github/discovery/ranking/repositoryRanker.js';
import { GitHubDiscoveryConfigSchema } from '../../../../src/plugins/github/discovery/types/index.js';

describe('RepositoryRanker & Anti-Pattern Filters', () => {
  const config = GitHubDiscoveryConfigSchema.parse({});
  const ranker = new RepositoryRanker(config);

  it('selects high-quality repositories and computes 6-factor composite score', () => {
    const candidates = [
      {
        repository: 'pallets/flask',
        owner: 'pallets',
        name: 'flask',
        description: 'The Python micro framework for building web applications.',
        language: 'Python',
        stars: 68000,
        forks: 24000,
        isFork: false,
        isArchived: false,
        license: 'BSD-3-Clause',
        topics: ['python', 'web', 'framework'],
        updatedAt: new Date().toISOString(),
        createdAt: '2010-04-06T15:00:00Z',
        sizeKb: 5000,
        score: 0,
        estimatedCodeTokens: 400000,
      },
    ];

    const { selected, rejected } = ranker.rankCandidates(candidates);
    expect(selected.length).toBe(1);
    expect(rejected.length).toBe(0);
    expect(selected[0].score).toBeGreaterThanOrEqual(0.70);
  });

  it('rejects forks, archived repositories, and homework/coursework dumps', () => {
    const candidates = [
      // Forked repo
      {
        repository: 'user/flask-fork',
        owner: 'user',
        name: 'flask-fork',
        description: 'My fork of flask',
        language: 'Python',
        stars: 5,
        forks: 1,
        isFork: true,
        isArchived: false,
        license: 'BSD-3-Clause',
        topics: [],
        sizeKb: 5000,
        score: 0,
        estimatedCodeTokens: 100000,
      },
      // Archived repo
      {
        repository: 'old/abandoned-project',
        owner: 'old',
        name: 'abandoned-project',
        description: 'Old project not maintained',
        language: 'TypeScript',
        stars: 500,
        forks: 50,
        isFork: false,
        isArchived: true,
        license: 'MIT',
        topics: [],
        sizeKb: 500,
        score: 0,
        estimatedCodeTokens: 50000,
      },
      // Homework dump
      {
        repository: 'student/cs101-homework-assignments',
        owner: 'student',
        name: 'cs101-homework-assignments',
        description: 'Solutions for CS101 coursework assignments',
        language: 'Python',
        stars: 12,
        forks: 2,
        isFork: false,
        isArchived: false,
        license: 'MIT',
        topics: ['homework', 'coursework'],
        sizeKb: 200,
        score: 0,
        estimatedCodeTokens: 20000,
      },
    ];

    const { selected, rejected } = ranker.rankCandidates(candidates);
    expect(selected.length).toBe(0);
    expect(rejected.length).toBe(3);
    expect(rejected[0].rejectionReason).toContain('Forked');
    expect(rejected[1].rejectionReason).toContain('Archived');
    expect(rejected[2].rejectionReason).toContain('homework');
  });
});
