import fs from 'node:fs';
import path from 'node:path';
import { StackOverflowCollector } from '../plugins/stackoverflow/stackOverflowCollector.js';
import { GitHubIssueCollector } from '../plugins/github/githubIssueCollector.js';
import { StackFilter } from '../transformers/stackoverflow/filter/stackFilter.js';
import { StackQuestion, StackAnswer } from '../plugins/stackoverflow/types/index.js';
import { SFTNormalizer } from './normalizer.js';
import { SFTQualityFilter } from './filter.js';
import { SFTDeduplicator } from './dedup.js';
import type { SFTSample, SFTStats, SFTExporterOptions, SFTDataPipelineConfig, SourceConfig } from './types.js';

export type { SFTExporterOptions };

/**
 * Seeded Mulberry32 Pseudo-Random Number Generator for deterministic shuffling.
 */
function createSeededRandom(seed: number) {
  let state = seed >>> 0;
  return function random() {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Deterministically shuffles an array using a PRNG random function.
 */
function seededShuffle<T>(array: T[], rng: () => number): T[] {
  const result = [...array];
  for (let i = result.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [result[i], result[j]] = [result[j], result[i]];
  }
  return result;
}

export class SFTExporter {
  private readonly normalizer: SFTNormalizer;
  private readonly filter: SFTQualityFilter;
  private readonly deduplicator: SFTDeduplicator;
  private readonly stackFilter: StackFilter;

  constructor(
    customNormalizer?: SFTNormalizer,
    customFilter?: SFTQualityFilter,
    customDeduplicator?: SFTDeduplicator
  ) {
    this.stackFilter = new StackFilter();
    this.normalizer = customNormalizer || new SFTNormalizer(this.stackFilter);
    this.filter = customFilter || new SFTQualityFilter();
    this.deduplicator = customDeduplicator || new SFTDeduplicator();
  }

  /**
   * Loads default configuration from config/sft_data.json if present.
   */
  public loadConfig(configPath?: string): SFTDataPipelineConfig {
    const targetPath = configPath || path.join(process.cwd(), 'config', 'sft_data.json');
    try {
      if (fs.existsSync(targetPath)) {
        const content = fs.readFileSync(targetPath, 'utf-8');
        return JSON.parse(content) as SFTDataPipelineConfig;
      }
    } catch (err) {
      console.warn(`[ExportSFT] Could not read configuration from "${targetPath}". Using defaults.`);
    }

    return {
      targetExamples: 1000,
      preparedOutputPath: 'data/sft/sft_prepared.jsonl',
      seed: 42,
      sources: {
        stackoverflow: {
          enabled: true,
          percentage: 100,
          tags: ['python', 'javascript', 'typescript', 'reactjs', 'docker', 'git'],
          maxQuestionsPerTag: 200,
          minScore: 1,
          acceptedAnswersOnly: false,
        },
      },
    };
  }

  /**
   * Executes the TypeScript SFT acquisition, candidate collection, hard candidate validation,
   * config-driven percentage balancing, seeded shuffling, and export pipeline.
   */
  public async exportDataset(options?: SFTExporterOptions): Promise<{
    stats: SFTStats;
    samples: SFTSample[];
    previewSamples: SFTSample[];
  }> {
    const baseConfig = this.loadConfig(options?.configPath);

    const targetExamples = options?.targetExamples ?? baseConfig.targetExamples ?? 1000;
    const preparedOutputPath = options?.preparedOutputPath ?? baseConfig.preparedOutputPath ?? 'data/sft/sft_prepared.jsonl';
    const seed = options?.seed ?? baseConfig.seed ?? 42;
    const sourcesMap: Record<string, SourceConfig> = options?.sources ?? baseConfig.sources ?? {
      stackoverflow: { enabled: true, percentage: 100 },
    };

    const baseDir = path.dirname(preparedOutputPath);
    const rawOutputDir = options?.rawOutputDir || path.join(baseDir, 'raw');
    const curatedOutputDir = options?.curatedOutputDir || path.join(baseDir, 'curated');
    const previewOutputDir = path.join(baseDir, 'preview');

    console.log(`\n========================================`);
    console.log(`  LAUNCHING CONFIG-DRIVEN SFT PIPELINE`);
    console.log(`========================================`);
    console.log(`Target Dataset Size      : ${targetExamples} examples`);
    console.log(`Random Shuffle Seed      : ${seed}`);
    console.log(`Prepared Output Path     : ${preparedOutputPath}`);
    console.log(`Configured Sources       :`, Object.keys(sourcesMap).join(', '), `\n`);

    // Ensure directories exist
    fs.mkdirSync(rawOutputDir, { recursive: true });
    fs.mkdirSync(curatedOutputDir, { recursive: true });
    fs.mkdirSync(path.dirname(preparedOutputPath), { recursive: true });

    const candidatePools: Record<string, SFTSample[]> = {};
    const availableCandidateCounts: Record<string, number> = {};

    let totalCollected = 0;
    let totalRejected = 0;
    let totalAccepted = 0;
    let acceptedAnswerCount = 0;
    let totalQuestionLength = 0;
    let totalAnswerLength = 0;
    const tagDistribution: Record<string, number> = {};

    // 1. Process each enabled data source into candidate pools
    for (const [sourceName, sourceConfig] of Object.entries(sourcesMap)) {
      availableCandidateCounts[sourceName] = 0;
      candidatePools[sourceName] = [];

      if (!sourceConfig.enabled) {
        console.log(`[Source Balancer] Source '${sourceName}' is DISABLED in config. Skipping.`);
        continue;
      }

      console.log(`[Source Balancer] Processing candidate pool for enabled source '${sourceName}'...`);

      if (sourceName === 'stackoverflow') {
        const tags = sourceConfig.tags || ['python', 'javascript', 'typescript', 'reactjs', 'docker', 'git'];
        const maxQuestionsPerTag = sourceConfig.maxQuestionsPerTag || 200;
        const minScore = sourceConfig.minScore ?? 1;
        const acceptedAnswersOnly = sourceConfig.acceptedAnswersOnly ?? false;

        const collector = new StackOverflowCollector();
        const rawDatasets = await collector.collect({
          tags,
          maxQuestions: maxQuestionsPerTag,
          minScore,
          acceptedAnswersOnly,
          fresh: (sourceConfig as any).fresh ?? false,
        });

        const rawRecords: any[] = [];
        const acceptedSamples: SFTSample[] = [];

        for (const dataset of rawDatasets) {
          const tag = dataset.tag;
          tagDistribution[tag] = 0;

          for (const question of dataset.questions) {
            totalCollected++;
            rawRecords.push(question);

            const bestAnswer: StackAnswer | null = this.stackFilter.selectBestAnswer(question.answers);
            if (!bestAnswer) {
              totalRejected++;
              continue;
            }

            const sample = this.normalizer.normalizeStackQuestion(question, bestAnswer);
            if (!sample) {
              totalRejected++;
              continue;
            }

            const filterResult = this.filter.validateSample(sample);
            if (!filterResult.isValid) {
              totalRejected++;
              continue;
            }

            totalAccepted++;
            acceptedSamples.push(sample);
            tagDistribution[tag] = (tagDistribution[tag] || 0) + 1;

            if (sample.metadata?.isAccepted) {
              acceptedAnswerCount++;
            }

            const userMsg = sample.messages.find((m) => m.role === 'user')?.content || '';
            const asstMsg = sample.messages.find((m) => m.role === 'assistant')?.content || '';

            totalQuestionLength += userMsg.length;
            totalAnswerLength += asstMsg.length;
          }
        }

        // Save raw and curated output for stackoverflow
        const rawFile = path.join(rawOutputDir, 'stackoverflow.jsonl');
        fs.writeFileSync(rawFile, rawRecords.map((r) => JSON.stringify(r)).join('\n') + '\n', 'utf-8');

        const curatedFile = path.join(curatedOutputDir, 'stackoverflow.jsonl');
        fs.writeFileSync(curatedFile, acceptedSamples.map((s) => JSON.stringify(s)).join('\n') + '\n', 'utf-8');

        candidatePools[sourceName] = acceptedSamples;
        availableCandidateCounts[sourceName] = acceptedSamples.length;
      } else if (sourceName === 'github') {
        const ghCollector = new GitHubIssueCollector();
        const ghSamples = await ghCollector.collect({
          repositories: sourceConfig.repositories,
          contentTypes: sourceConfig.contentTypes,
          state: sourceConfig.state,
          labels: sourceConfig.labels,
          minComments: sourceConfig.minComments,
          maxIssuesPerRepo: sourceConfig.maxIssuesPerRepo || 50,
          outputDir: curatedOutputDir,
        });

        candidatePools[sourceName] = ghSamples;
        availableCandidateCounts[sourceName] = ghSamples.length;
      } else {
        // Generic candidate pool loader for future sources
        const curatedFile = path.join(curatedOutputDir, `${sourceName}.jsonl`);
        if (fs.existsSync(curatedFile)) {
          const lines = fs.readFileSync(curatedFile, 'utf-8').split('\n').filter(Boolean);
          const loadedSamples: SFTSample[] = lines.map((l) => JSON.parse(l));
          candidatePools[sourceName] = loadedSamples;
        } else {
          candidatePools[sourceName] = [];
        }
      }
    }

    // 2. Perform 3-Stage Global Deduplication Across All Enabled Sources
    const allRawCandidates: SFTSample[] = [];
    for (const [sourceName, sourceConfig] of Object.entries(sourcesMap)) {
      if (sourceConfig.enabled && candidatePools[sourceName]) {
        allRawCandidates.push(...candidatePools[sourceName]);
      }
    }

    const dedupEngine = new SFTDeduplicator({
      ...baseConfig.deduplication,
      previewDir: previewOutputDir,
    });
    const { uniqueSamples, report: dedupReport } = dedupEngine.deduplicate(allRawCandidates);

    console.log(`[Deduplicator] Global Deduplication Completed:`);
    console.log(`  Total Raw Candidates  : ${dedupReport.totalCandidates}`);
    console.log(`  Exact Duplicates      : ${dedupReport.exactDuplicates}`);
    console.log(`  Normalized Duplicates : ${dedupReport.normalizedDuplicates}`);
    console.log(`  Semantic Duplicates   : ${dedupReport.semanticDuplicates}`);
    console.log(`  Unique Retained       : ${dedupReport.uniqueExamples}`);
    console.log(`  Cross-Source Dups     : ${dedupReport.crossSourceDuplicates}`);
    console.log(`  Saved Dedup Review    : ${path.join(previewOutputDir, 'dedup_review.jsonl')}\n`);

    // Re-partition unique samples back into source candidate pools
    for (const sourceName of Object.keys(sourcesMap)) {
      candidatePools[sourceName] = [];
    }
    for (const sample of uniqueSamples) {
      const src = sample.source || 'unknown';
      if (!candidatePools[src]) candidatePools[src] = [];
      candidatePools[src].push(sample);
    }
    for (const [sourceName, pool] of Object.entries(candidatePools)) {
      availableCandidateCounts[sourceName] = pool.length;
    }

    // If targetExamples <= 0 or -1, automatically export all available unique candidates
    let effectiveTargetExamples = targetExamples;
    if (effectiveTargetExamples <= 0) {
      let totalAvailable = 0;
      for (const [sourceName, sourceConfig] of Object.entries(sourcesMap)) {
        if (sourceConfig.enabled) {
          totalAvailable += availableCandidateCounts[sourceName] || 0;
        }
      }
      effectiveTargetExamples = totalAvailable;
      console.log(`[Source Balancer] 'targetExamples' is set to ${targetExamples} (ALL). Exporting all ${effectiveTargetExamples} available candidates.\n`);
    }

    // 3. Compute Source Quotas & Gracefully Export All Valid Candidates
    const configuredTargets: Record<string, number> = {};
    const requiredCounts: Record<string, number> = {};
    const finalTakeCounts: Record<string, number> = {};

    for (const [sourceName, sourceConfig] of Object.entries(sourcesMap)) {
      if (!sourceConfig.enabled) continue;

      const percentage = sourceConfig.percentage || 0;
      configuredTargets[sourceName] = percentage;

      const available = availableCandidateCounts[sourceName] || 0;
      const requested = effectiveTargetExamples > 0
        ? Math.floor(effectiveTargetExamples * (percentage / 100))
        : available;

      const actualTake = Math.min(available, requested);
      requiredCounts[sourceName] = requested;
      finalTakeCounts[sourceName] = actualTake;

      if (available < requested && effectiveTargetExamples > 0) {
        console.log(
          `[Source Balancer] Notice for '${sourceName}': Target requested ${requested} candidates (${percentage}%), but ${available} valid candidates passed processing. Exporting all ${available} valid candidates.`
        );
      }
    }

    // 4. Select Valid Candidate Proportions & Merge
    const selectedSamples: SFTSample[] = [];
    const finalCounts: Record<string, number> = {};
    const finalPercentages: Record<string, number> = {};

    for (const [sourceName, sourceConfig] of Object.entries(sourcesMap)) {
      if (!sourceConfig.enabled) continue;

      const takeCount = finalTakeCounts[sourceName] || 0;
      const candidates = candidatePools[sourceName] || [];
      const selected = candidates.slice(0, takeCount);

      selectedSamples.push(...selected);
      finalCounts[sourceName] = selected.length;
    }

    const totalSelected = selectedSamples.length;
    for (const [sourceName, count] of Object.entries(finalCounts)) {
      finalPercentages[sourceName] = totalSelected > 0 ? (count / totalSelected) * 100 : 0;
    }

    // 4. Apply Deterministic Seeded Shuffle using PRNG
    const rng = createSeededRandom(seed);
    const finalShuffledSamples = seededShuffle(selectedSamples, rng);

    // 5. Write Final Prepared JSONL Output Dataset
    fs.writeFileSync(preparedOutputPath, finalShuffledSamples.map((s) => JSON.stringify(s)).join('\n') + '\n', 'utf-8');

    // 6. Write Preview JSONL Output Dataset
    const previewSamples = finalShuffledSamples.slice(0, 100);
    const previewFile = path.join(baseDir, 'preview.jsonl');
    fs.writeFileSync(previewFile, previewSamples.map((s) => JSON.stringify(s)).join('\n') + '\n', 'utf-8');

    const stats: SFTStats = {
      totalCollected,
      totalRejected,
      totalAccepted,
      exactDuplicatesRemoved: dedupReport.exactDuplicates,
      normalizedDuplicatesRemoved: dedupReport.normalizedDuplicates,
      acceptedAnswerCount,
      acceptedAnswerPercentage: totalAccepted > 0 ? (acceptedAnswerCount / totalAccepted) * 100 : 0,
      avgQuestionLength: totalAccepted > 0 ? Math.round(totalQuestionLength / totalAccepted) : 0,
      avgAnswerLength: totalAccepted > 0 ? Math.round(totalAnswerLength / totalAccepted) : 0,
      tagDistribution,
      sourceBalancing: {
        configuredTargets,
        finalCounts,
        finalPercentages,
        availableCandidates: availableCandidateCounts,
      },
    };

    console.log(`\n========================================`);
    console.log(`  TYPESCRIPT SFT DATASET STATS REPORT`);
    console.log(`========================================`);
    console.log(`Configured Target Dataset Size : ${targetExamples}`);
    console.log(`Final Selected Dataset Size   : ${totalSelected}`);
    console.log(`Random Shuffle Seed           : ${seed}`);
    console.log(`Prepared Output File          : ${preparedOutputPath}\n`);

    console.log(`Source Distribution Statistics:`);
    for (const [sourceName, sourceConfig] of Object.entries(sourcesMap)) {
      if (!sourceConfig.enabled) continue;
      const targetPct = configuredTargets[sourceName];
      const selected = finalCounts[sourceName] || 0;
      const available = availableCandidateCounts[sourceName] || 0;
      const actualPct = finalPercentages[sourceName] || 0;

      console.log(
        `  - ${sourceName.padEnd(14)}: Target: ${targetPct}% (${requiredCounts[sourceName]}) | Selected: ${selected} / Available: ${available} | Final Actual: ${actualPct.toFixed(1)}%`
      );
    }

    console.log(`========================================\n`);
    console.log(`Saved Files:`);
    console.log(`  Prepared Output  : ${preparedOutputPath} (${finalShuffledSamples.length} samples)`);
    console.log(`  Preview Output   : ${previewFile} (${previewSamples.length} samples)\n`);

    return { stats, samples: finalShuffledSamples, previewSamples };
  }
}
