import type { GitHubDiscoveryConfig, RepositoryCandidate } from '../types/index.js';

export interface RankingResult {
  selected: RepositoryCandidate[];
  rejected: RepositoryCandidate[];
}

export class RepositoryRanker {
  private config: GitHubDiscoveryConfig;

  private static readonly JUNK_PATTERNS = [
    /\b(homework|coursework|assignment|assignments)\b/i,
    /\b(100-days-of-code|100daysofcode|30daysofcode)\b/i,
    /\b(leetcode|hackerrank|codewars|algo-expert)\b/i,
    /\b(interview-prep|interview-questions|coding-interview)\b/i,
    /\b(tutorial-demo|starter-template|dummy-project)\b/i,
    /\b(dotfiles|personal-website|my-portfolio|cv-resume)\b/i,
  ];

  constructor(config: GitHubDiscoveryConfig) {
    this.config = config;
  }

  /**
   * Ranks and filters repository candidates against hard noise filters and 6-factor composite quality scoring.
   */
  public rankCandidates(candidates: RepositoryCandidate[]): RankingResult {
    const selected: RepositoryCandidate[] = [];
    const rejected: RepositoryCandidate[] = [];
    const seen = new Set<string>();

    for (const c of candidates) {
      const repoKey = c.repository.toLowerCase().trim();
      if (seen.has(repoKey)) {
        continue;
      }
      seen.add(repoKey);

      // 1. Hard Filter: Forks & Archived
      if (c.isFork) {
        c.rejectionReason = 'Forked repository';
        rejected.push(c);
        continue;
      }
      if (c.isArchived) {
        c.rejectionReason = 'Archived/Inactive repository';
        rejected.push(c);
        continue;
      }

      // 2. Hard Filter: Size Bounds (< 20 KB total size)
      if (c.sizeKb > 0 && c.sizeKb < 20) {
        c.rejectionReason = `Repository too small (${c.sizeKb} KB)`;
        rejected.push(c);
        continue;
      }

      // 3. Hard Filter: Homework, LeetCode, Tutorial Dumps
      const targetText = `${c.name} ${c.description} ${c.topics.join(' ')}`;
      const isJunk = RepositoryRanker.JUNK_PATTERNS.some((p) => p.test(targetText));
      if (isJunk && c.stars < 200) {
        c.rejectionReason = 'Tutorial/Coursework/LeetCode homework dump';
        rejected.push(c);
        continue;
      }

      // --- 6-Factor Composite Quality Scoring ---

      // Factor 1: Popularity (0.25) — Logarithmic star & fork curve (100 to 50,000 stars)
      const starScore = Math.min(1.0, Math.log10(Math.max(1, c.stars)) / Math.log10(50000));
      const forkScore = Math.min(1.0, Math.log10(Math.max(1, c.forks)) / Math.log10(10000));
      const popularityScore = starScore * 0.7 + forkScore * 0.3;

      // Factor 2: Activity (0.20) — Recency of last update
      let activityScore = 0.5;
      if (c.updatedAt) {
        const updateDate = new Date(c.updatedAt).getTime();
        const now = Date.now();
        const daysSinceUpdate = (now - updateDate) / (1000 * 60 * 60 * 24);
        if (daysSinceUpdate <= 90) activityScore = 1.0;
        else if (daysSinceUpdate <= 365) activityScore = 0.8;
        else if (daysSinceUpdate <= 730) activityScore = 0.5;
        else activityScore = 0.2;
      }

      // Factor 3: Code Density (0.20) — Adequate codebase size (100KB - 50MB)
      let codeDensityScore = 0.7;
      if (c.sizeKb >= 100 && c.sizeKb <= 100000) {
        codeDensityScore = 1.0;
      } else if (c.sizeKb > 100000) {
        codeDensityScore = 0.6; // mega-monorepos or asset-heavy
      }

      // Factor 4: Documentation Quality (0.15) — Presence of meaningful description & topics
      let docQualityScore = 0.4;
      if (c.description && c.description.trim().length > 20) docQualityScore += 0.3;
      if (c.topics && c.topics.length > 0) docQualityScore += 0.3;
      docQualityScore = Math.min(1.0, docQualityScore);

      // Factor 5: Contributor & Fork Depth (0.10)
      const contributorDepthScore = Math.min(1.0, Math.max(0.3, (c.forks / Math.max(1, c.stars)) * 3));

      // Factor 6: Project Maturity (0.10) — Created age
      let maturityScore = 0.6;
      if (c.createdAt) {
        const ageYears = (Date.now() - new Date(c.createdAt).getTime()) / (1000 * 60 * 60 * 24 * 365);
        if (ageYears >= 2) maturityScore = 1.0;
        else if (ageYears >= 1) maturityScore = 0.8;
      }

      const compositeScore =
        popularityScore * 0.25 +
        activityScore * 0.20 +
        codeDensityScore * 0.20 +
        docQualityScore * 0.15 +
        contributorDepthScore * 0.10 +
        maturityScore * 0.10;

      c.score = Number(compositeScore.toFixed(3));

      if (c.score >= this.config.minRepositoryScore) {
        selected.push(c);
      } else {
        c.rejectionReason = `Score (${c.score}) below threshold (${this.config.minRepositoryScore})`;
        rejected.push(c);
      }
    }

    // Sort selected descending by score
    selected.sort((a, b) => b.score - a.score);

    return { selected, rejected };
  }
}
