import { CpConfigLoader } from './config/cpConfigLoader.js';
import { CpConfig, CpConfigInput } from './config/cpConfig.js';
import { CpStorage } from './storage/cpStorage.js';
import { CsesCollector } from './collectors/csesCollector.js';
import { CpAlgorithmsCollector } from './collectors/cpAlgorithmsCollector.js';
import { ProjectEulerCollector } from './collectors/projectEulerCollector.js';
import { CpRepoStreamer } from './collectors/cpRepoStreamer.js';

export type CpProgressCallback = (msg: string) => void;

export class CpCollector {
  private readonly configLoader: CpConfigLoader;
  private readonly csesCollector: CsesCollector;
  private readonly cpAlgorithmsCollector: CpAlgorithmsCollector;
  private readonly projectEulerCollector: ProjectEulerCollector;
  private readonly repoStreamer: CpRepoStreamer;

  constructor() {
    this.configLoader = new CpConfigLoader();
    this.csesCollector = new CsesCollector();
    this.cpAlgorithmsCollector = new CpAlgorithmsCollector();
    this.projectEulerCollector = new ProjectEulerCollector();
    this.repoStreamer = new CpRepoStreamer();
  }

  public async collect(
    input?: CpConfigInput,
    onProgress?: CpProgressCallback
  ): Promise<{
    totalHarvested: number;
    totalEstimatedTokens: number;
    outputFiles: string[];
  }> {
    const config: CpConfig = this.configLoader.load(input);
    const storage = new CpStorage(config.outputDir);

    const log = (msg: string) => {
      if (onProgress) onProgress(msg);
      else console.log(msg);
    };

    log(`🚀 Starting Competitive Programming & Algorithmic Problem Ingestion Engine...`);
    log(`Target Tokens  : ~${(config.targetTokens / 1_000_000).toFixed(2)} Million tokens`);
    log(`Target Sources : ${config.sources.join(', ')}`);
    log(`Output Directory: "${config.outputDir}"\n`);

    const outputFiles: string[] = [];
    let totalHarvested = 0;
    let totalEstimatedTokens = 0;

    // 1. CSES Problem Set
    if (config.sources.includes('cses') && totalEstimatedTokens < config.targetTokens) {
      log(`📥 [CSES] Ingesting standard university CSES Problem Set...`);
      const csesProblems = await this.csesCollector.collectAll(config.requestTimeoutMs);
      if (csesProblems.length > 0) {
        const file = await storage.saveDataset('cses.json', {
          source: 'cses',
          totalProblems: csesProblems.length,
          crawledAt: new Date().toISOString(),
          problems: csesProblems,
        });
        outputFiles.push(file);
        totalHarvested += csesProblems.length;
        const tokens = csesProblems.reduce((acc, p) => acc + Math.ceil(p.description.length / 4), 0);
        totalEstimatedTokens += tokens;
        log(`  ✅ [CSES] Harvested ${csesProblems.length} algorithmic problems (~${(tokens / 1_000_000).toFixed(2)}M tokens).`);
      }
    }

    // 2. CP-Algorithms
    if (config.sources.includes('cp-algorithms') && totalEstimatedTokens < config.targetTokens) {
      log(`📥 [CP-Algorithms] Ingesting algorithm theory and reference implementations...`);
      const algoProblems = await this.cpAlgorithmsCollector.collectAll(config.requestTimeoutMs);
      if (algoProblems.length > 0) {
        const file = await storage.saveDataset('cp_algorithms.json', {
          source: 'cp-algorithms',
          totalProblems: algoProblems.length,
          crawledAt: new Date().toISOString(),
          problems: algoProblems,
        });
        outputFiles.push(file);
        totalHarvested += algoProblems.length;
        const tokens = algoProblems.reduce((acc, p) => acc + Math.ceil((p.solutionEditorial || '').length / 4), 0);
        totalEstimatedTokens += tokens;
        log(`  ✅ [CP-Algorithms] Harvested ${algoProblems.length} in-depth algorithm guides (~${(tokens / 1_000_000).toFixed(2)}M tokens).`);
      }
    }

    // 3. Project Euler
    if (config.sources.includes('project-euler') && totalEstimatedTokens < config.targetTokens) {
      log(`📥 [Project Euler] Ingesting math & number-theory problem benchmarks...`);
      const eulerProblems = await this.projectEulerCollector.collectAll(100, config.requestTimeoutMs);
      if (eulerProblems.length > 0) {
        const file = await storage.saveDataset('project_euler.json', {
          source: 'project-euler',
          totalProblems: eulerProblems.length,
          crawledAt: new Date().toISOString(),
          problems: eulerProblems,
        });
        outputFiles.push(file);
        totalHarvested += eulerProblems.length;
        const tokens = eulerProblems.reduce((acc, p) => acc + Math.ceil(p.description.length / 4), 0);
        totalEstimatedTokens += tokens;
        log(`  ✅ [Project Euler] Harvested ${eulerProblems.length} mathematical challenges (~${(tokens / 1_000_000).toFixed(2)}M tokens).`);
      }
    }

    // 4. Open-Source Algorithmic Repositories Streamer
    if (config.sources.includes('github-algorithms') && config.repositories.length > 0) {
      log(`\n📥 [Algorithmic Repositories] Streaming open algorithmic codebases & problem sets...`);

      for (const repoRef of config.repositories) {
        if (totalEstimatedTokens >= config.targetTokens) {
          log(`\n🎯 Target token threshold reached (~${(totalEstimatedTokens / 1_000_000).toFixed(2)}M tokens). Halting collection.`);
          break;
        }

        const result = await this.repoStreamer.streamRepository(repoRef, config.requestTimeoutMs, log);
        if (result.problems.length > 0) {
          const safeName = `algo_${repoRef.owner.toLowerCase()}_${repoRef.repo.toLowerCase()}.json`;
          const file = await storage.saveDataset(safeName, {
            source: 'cses', // schema union compatibility
            totalProblems: result.problems.length,
            crawledAt: new Date().toISOString(),
            problems: result.problems,
          });
          outputFiles.push(file);
          totalHarvested += result.problems.length;
          totalEstimatedTokens += result.estimatedTokens;
          log(`  📊 Current Cumulative Progress: ${totalHarvested.toLocaleString()} records (~${(totalEstimatedTokens / 1_000_000).toFixed(2)}M tokens)`);
        }
      }
    }

    log(`\n======================================================================`);
    log(`        📊 COMPETITIVE PROGRAMMING HARVEST SUMMARY REPORT             `);
    log(`======================================================================`);
    log(`  Total Problems & Algorithms Ingested: ${totalHarvested.toLocaleString()}`);
    log(`  Total Estimated Tokens              : ~${(totalEstimatedTokens / 1_000_000).toFixed(2)} Million tokens (~${totalEstimatedTokens.toLocaleString()} tokens)`);
    log(`  Saved Datasets                      : ${outputFiles.length}`);
    log(`  Output Directory                    : "${config.outputDir}"`);
    log(`======================================================================\n`);

    return {
      totalHarvested,
      totalEstimatedTokens,
      outputFiles,
    };
  }
}
