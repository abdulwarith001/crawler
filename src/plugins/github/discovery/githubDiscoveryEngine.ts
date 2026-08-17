import type { GitHubDiscoveryConfig, RepositoryCandidate } from './types/index.js';
import { SeedRepositoryDiscovery } from './sources/seedRepositoryDiscovery.js';
import { GitHubSearchDiscovery } from './sources/githubSearchDiscovery.js';
import { BigQueryDiscovery } from './sources/bigQueryDiscovery.js';
import { RepositoryRanker } from './ranking/repositoryRanker.js';
import { RepositoryManifest } from './storage/repositoryManifest.js';

export interface DiscoverySummary {
  totalDiscovered: number;
  totalSelected: number;
  totalRejected: number;
  totalEstimatedTokens: number;
  selectedPath: string;
  languageBreakdown: Record<string, { count: number; estimatedTokens: number }>;
}

export class GitHubDiscoveryEngine {
  private config: GitHubDiscoveryConfig;
  private ranker: RepositoryRanker;
  private manifest: RepositoryManifest;

  constructor(config: GitHubDiscoveryConfig) {
    this.config = config;
    this.ranker = new RepositoryRanker(config);
    this.manifest = new RepositoryManifest(config);
  }

  public async runDiscovery(
    externalManifestPath?: string,
    log: (msg: string) => void = console.log
  ): Promise<DiscoverySummary> {
    log('[GITHUB DISCOVERY] 🚀 Launching Automated GitHub Repository Discovery Engine...');

    const candidatePool: RepositoryCandidate[] = [];

    // 1. Ingest Foundational Seed Registry
    const seeds = SeedRepositoryDiscovery.getSeeds();
    log(`[GITHUB DISCOVERY] 🌱 Loaded ${seeds.length} foundational seed repositories.`);
    candidatePool.push(...seeds);

    // 2. Ingest Optional External / BigQuery Manifest
    if (externalManifestPath) {
      log(`[GITHUB DISCOVERY] 📊 Ingesting external manifest from "${externalManifestPath}"...`);
      const bqCandidates = await BigQueryDiscovery.importManifest(externalManifestPath);
      log(`[GITHUB DISCOVERY] 📊 Loaded ${bqCandidates.length} repositories from external manifest.`);
      candidatePool.push(...bqCandidates);
    }

    // 3. Discover via GitHub Search API
    const searchAdapter = new GitHubSearchDiscovery(this.config);
    const searchCandidates = await searchAdapter.discoverCandidates(log);
    log(`[GITHUB DISCOVERY] 🔍 Harvested ${searchCandidates.length} repositories from GitHub Search API.`);
    candidatePool.push(...searchCandidates);

    log(`[GITHUB DISCOVERY] ⚖️ Ranking & Filtering ${candidatePool.length} total candidate repositories...`);
    const { selected, rejected } = this.ranker.rankCandidates(candidatePool);

    // Generate output manifests
    const paths = await this.manifest.writeManifests(candidatePool, selected, rejected);
    log(`[GITHUB DISCOVERY] 💾 Saved ${selected.length} selected repositories to "${paths.selectedPath}".`);
    log(`[GITHUB DISCOVERY] 🗑️ Saved ${rejected.length} rejected candidate records to "${paths.rejectedPath}".`);

    // Compute language & token breakdown
    const languageBreakdown: Record<string, { count: number; estimatedTokens: number }> = {};
    let totalEstimatedTokens = 0;

    for (const r of selected) {
      const lang = r.language || 'Unknown';
      if (!languageBreakdown[lang]) {
        languageBreakdown[lang] = { count: 0, estimatedTokens: 0 };
      }
      languageBreakdown[lang].count++;
      languageBreakdown[lang].estimatedTokens += r.estimatedCodeTokens;
      totalEstimatedTokens += r.estimatedCodeTokens;
    }

    this.printSummary(selected.length, rejected.length, totalEstimatedTokens, languageBreakdown, log);

    return {
      totalDiscovered: candidatePool.length,
      totalSelected: selected.length,
      totalRejected: rejected.length,
      totalEstimatedTokens,
      selectedPath: paths.selectedPath,
      languageBreakdown,
    };
  }

  private printSummary(
    selectedCount: number,
    rejectedCount: number,
    totalTokens: number,
    breakdown: Record<string, { count: number; estimatedTokens: number }>,
    log: (msg: string) => void
  ): void {
    log('\n======================================================================');
    log('             📊 GITHUB REPOSITORY DISCOVERY SUMMARY REPORT            ');
    log('======================================================================');
    log('Language        | Selected Repos | Est. Code Tokens                   ');
    log('----------------+----------------+------------------------------------');
    for (const [lang, stats] of Object.entries(breakdown)) {
      const l = lang.padEnd(15);
      const c = String(stats.count).padStart(14);
      const t = `~${(stats.estimatedTokens / 1_000_000).toFixed(2)}M tokens`.padStart(34);
      log(`${l} | ${c} | ${t}`);
    }
    log('======================================================================');
    log(`TOTAL SELECTED REPOSITORIES : ${selectedCount.toLocaleString()}`);
    log(`TOTAL REJECTED CANDIDATES   : ${rejectedCount.toLocaleString()}`);
    log(`ESTIMATED TOTAL CODE TOKENS : ~${(totalTokens / 1_000_000).toFixed(2)} Million tokens`);
    log('======================================================================\n');
  }
}
