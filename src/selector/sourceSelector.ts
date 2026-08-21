import fs from 'node:fs/promises';
import { createReadStream, createWriteStream, existsSync } from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import readline from 'node:readline';
import { SelectionConfig, SelectionConfigInput, SelectionReport, SelectionSourceReport, SelectionLanguageStats } from './types/index.js';
import { SelectionConfigLoader } from './config/selectionConfigLoader.js';
import { CorpusDocument } from '../corpus/types/index.js';

export type SelectorProgressCallback = (msg: string) => void;

export class SourceSelector {
  private readonly configLoader: SelectionConfigLoader;

  constructor(configLoader?: SelectionConfigLoader) {
    this.configLoader = configLoader || new SelectionConfigLoader();
  }

  /**
   * Estimates tokens for a document if not already present in metadata.
   */
  private getDocTokens(doc: CorpusDocument): number {
    if (typeof doc.metadata?.estimatedTokens === 'number' && doc.metadata.estimatedTokens > 0) {
      return doc.metadata.estimatedTokens;
    }
    const textLen = (doc.text || '').length;
    return Math.max(1, Math.round(textLen / 4.0));
  }

  /**
   * Extracts language for GitHub documents.
   */
  private getDocLanguage(doc: CorpusDocument): string {
    const rawLang = doc.language || (doc.metadata as Record<string, any>)?.language;
    if (typeof rawLang === 'string' && rawLang.trim().length > 0) {
      return rawLang.trim();
    }
    return 'Unknown';
  }

  /**
   * Runs soft-budget source selection across all deduplicated source datasets.
   */
  public async selectCorpus(
    customConfig?: SelectionConfigInput,
    onProgress?: SelectorProgressCallback
  ): Promise<SelectionReport> {
    const config = this.configLoader.load(customConfig);
    const log = (msg: string) => {
      if (onProgress) onProgress(msg);
      else console.log(msg);
    };

    log(`======================================================`);
    log(`        🎯 SOURCE BUDGETING & SELECTION ENGINE       `);
    log(`======================================================`);
    log(`Input Dir   : "${config.inputDir}"`);
    log(`Output Dir  : "${config.outputDir}"`);
    log(`Report Path : "${config.reportOutputPath}"`);

    await fs.mkdir(config.outputDir, { recursive: true });

    if (!existsSync(config.inputDir)) {
      log(`⚠️ Input directory "${config.inputDir}" does not exist. Nothing to select.`);
      const emptyReport: SelectionReport = {
        totalCandidateTokens: 0,
        totalCandidateDocuments: 0,
        totalSelectedTokens: 0,
        totalSelectedDocuments: 0,
        sources: {},
        generatedAt: new Date().toISOString(),
      };
      await fs.writeFile(config.reportOutputPath, JSON.stringify(emptyReport, null, 2), 'utf-8');
      return emptyReport;
    }

    const files = await fs.readdir(config.inputDir);
    const jsonlFiles = files.filter(
      (f) => f.endsWith('.jsonl') && f !== 'deduplicated.jsonl' && f !== 'duplicates_removed_log.jsonl'
    );

    let totalCandidateTokens = 0;
    let totalCandidateDocs = 0;
    let totalSelectedTokens = 0;
    let totalSelectedDocs = 0;
    const sourceReports: Record<string, SelectionSourceReport> = {};

    for (const file of jsonlFiles) {
      const sourceName = file.replace(/\.jsonl$/i, '').toLowerCase();
      const filePath = path.join(config.inputDir, file);
      const outFilePath = path.join(config.outputDir, file);

      log(`\nProcessing source "${sourceName}" from "${file}"...`);

      if (sourceName === 'github') {
        const report = await this.selectGitHubSource(filePath, outFilePath, config, log);
        sourceReports[sourceName] = report;
        totalCandidateTokens += report.candidateTokens;
        totalCandidateDocs += report.candidateDocuments;
        totalSelectedTokens += report.selectedTokens;
        totalSelectedDocs += report.selectedDocuments;
      } else {
        const report = await this.selectStandardSource(sourceName, filePath, outFilePath, config, log);
        sourceReports[sourceName] = report;
        totalCandidateTokens += report.candidateTokens;
        totalCandidateDocs += report.candidateDocuments;
        totalSelectedTokens += report.selectedTokens;
        totalSelectedDocs += report.selectedDocuments;
      }
    }

    const report: SelectionReport = {
      totalCandidateTokens,
      totalCandidateDocuments: totalCandidateDocs,
      totalSelectedTokens,
      totalSelectedDocuments: totalSelectedDocs,
      sources: sourceReports,
      generatedAt: new Date().toISOString(),
    };

    await fs.mkdir(path.dirname(config.reportOutputPath), { recursive: true });
    await fs.writeFile(config.reportOutputPath, JSON.stringify(report, null, 2), 'utf-8');

    log(`\n======================================================`);
    log(`             📊 SELECTION SUMMARY REPORT              `);
    log(`======================================================`);
    log(`Total Candidate Tokens   : ~${(totalCandidateTokens / 1_000_000).toFixed(2)}M (${totalCandidateDocs.toLocaleString()} docs)`);
    log(`Total Selected Tokens    : ~${(totalSelectedTokens / 1_000_000).toFixed(2)}M (${totalSelectedDocs.toLocaleString()} docs)`);
    log(`------------------------------------------------------`);
    for (const [src, sReport] of Object.entries(sourceReports)) {
      const budgetStr = sReport.configuredBudget ? `Budget: ${(sReport.configuredBudget / 1_000_000).toFixed(1)}M` : `Budget: 100% Uncapped`;
      const overshootStr = sReport.overshootTokens > 0 ? ` (+${(sReport.overshootTokens / 1_000).toFixed(1)}k overshoot)` : '';
      log(`• ${src.padEnd(16)}: ~${(sReport.selectedTokens / 1_000_000).toFixed(2)}M tokens / ${sReport.selectedDocuments.toLocaleString()} docs [${budgetStr}]${overshootStr}`);

      if (src === 'github' && sReport.languages) {
        log(`\n  📌 GitHub Language Distribution:`);
        for (const [lang, lStats] of Object.entries(sReport.languages)) {
          const lBudgetStr = lStats.configuredBudget ? ` / ${(lStats.configuredBudget / 1_000_000).toFixed(1)}M budget` : '';
          const lOvershootStr = lStats.overshootTokens > 0 ? ` (+${(lStats.overshootTokens / 1_000).toFixed(1)}k)` : '';
          log(`    - ${lang.padEnd(14)}: ~${(lStats.selectedTokens / 1_000_000).toFixed(2)}M tokens (${lStats.selectedDocuments.toLocaleString()} docs)${lBudgetStr}${lOvershootStr}`);
        }
        log(``);
      }
    }
    log(`======================================================`);
    log(`Selection Report saved to "${config.reportOutputPath}"\n`);

    return report;
  }

  /**
   * Handles non-GitHub sources (Stack Overflow, Books, Reddit, DevDocs, Wikipedia, CP, CC, Docs).
   */
  private async selectStandardSource(
    sourceName: string,
    inputPath: string,
    outputPath: string,
    config: SelectionConfig,
    log: (msg: string) => void
  ): Promise<SelectionSourceReport> {
    const budget = config.sourceBudgets[sourceName] ?? null;
    const writeStream = createWriteStream(outputPath, { flags: 'w', encoding: 'utf-8' });
    const fileStream = createReadStream(inputPath, { encoding: 'utf-8' });
    const rl = readline.createInterface({ input: fileStream, crlfDelay: Infinity });

    let candidateTokens = 0;
    let candidateDocs = 0;
    let selectedTokens = 0;
    let selectedDocs = 0;
    let budgetReached = false;

    for await (const line of rl) {
      const trimmed = line.trim();
      if (!trimmed) continue;

      candidateDocs++;
      try {
        const doc: CorpusDocument = JSON.parse(trimmed);
        const tokens = this.getDocTokens(doc);
        candidateTokens += tokens;

        // If budget is unconfigured (null), select 100%
        if (budget === null) {
          writeStream.write(trimmed + '\n');
          selectedTokens += tokens;
          selectedDocs++;
          continue;
        }

        // Soft-budget rule: keep adding complete documents until budget is reached
        // If adding next document crosses budget, include it anyway, then stop!
        if (!budgetReached) {
          writeStream.write(trimmed + '\n');
          selectedTokens += tokens;
          selectedDocs++;

          if (selectedTokens >= budget) {
            budgetReached = true;
          }
        }
      } catch {
        // Skip malformed JSON
      }
    }

    writeStream.end();

    const overshootTokens = budget !== null ? Math.max(0, selectedTokens - budget) : 0;
    log(`  ✅ Selected ${selectedDocs.toLocaleString()} / ${candidateDocs.toLocaleString()} docs (~${(selectedTokens / 1_000_000).toFixed(2)}M tokens, overshoot: ${overshootTokens.toLocaleString()} tokens).`);

    return {
      source: sourceName,
      configuredBudget: budget,
      candidateTokens,
      candidateDocuments: candidateDocs,
      selectedTokens,
      selectedDocuments: selectedDocs,
      overshootTokens,
    };
  }

  /**
   * Handles 4-Phase Dynamic Whole-Repository GitHub Selection:
   * 1. Profiles all eligible files by repository (multi-language composition & composite quality score).
   * 2. Iteratively selects the best repository that satisfies current unmet language demand.
   * 3. Selects complete repositories atomically without slicing or cherry-picking.
   * 4. Accurately credits multi-language token contributions and fills residual capacity up to global budget.
   */
  private async selectGitHubSource(
    inputPath: string,
    outputPath: string,
    config: SelectionConfig,
    log: (msg: string) => void
  ): Promise<SelectionSourceReport> {
    const overallGithubBudget = config.sourceBudgets['github'] ?? null;
    const langBudgets = config.githubLanguageBudgets || {};

    let candidateTokens = 0;
    let candidateDocs = 0;
    let selectedTokens = 0;
    let selectedDocs = 0;

    const langStats: Record<string, SelectionLanguageStats> = {};
    interface GitHubRepoProfile {
      repoId: string;
      stars: number;
      totalQualityScore: number;
      docCount: number;
      totalTokens: number;
      languages: Record<string, number>;
      langDocs: Record<string, number>;
      tempFilePath: string;
    }
    const repoProfiles: Map<string, GitHubRepoProfile> = new Map();

    const tempDir = path.join(path.dirname(outputPath), '.tmp_github_repos');
    await fs.mkdir(tempDir, { recursive: true });

    const repoStreams: Record<string, any> = {};
    const fileStream = createReadStream(inputPath, { encoding: 'utf-8' });
    const rl = readline.createInterface({ input: fileStream, crlfDelay: Infinity });

    log(`  • Profiling candidate repositories and language compositions...`);
    let lastProfileLog = 0;

    for await (const line of rl) {
      const trimmed = line.trim();
      if (!trimmed) continue;

      candidateDocs++;
      if (candidateDocs - lastProfileLog >= 250000) {
        lastProfileLog = candidateDocs;
        log(`    - Scanned ${candidateDocs.toLocaleString()} GitHub documents (${repoProfiles.size.toLocaleString()} repos discovered)...`);
      }
      try {
        const doc: CorpusDocument = JSON.parse(trimmed);
        const tokens = this.getDocTokens(doc);
        const lang = this.getDocLanguage(doc);
        const repoId = (doc.metadata as any)?.repository || doc.title?.split(' - ')[0] || 'standalone_files';
        const repoHash = crypto.createHash('sha256').update(repoId).digest('hex').slice(0, 12);
        const safeSlug = `${repoId.replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 40)}_${repoHash}`;

        candidateTokens += tokens;

        if (!langStats[lang]) {
          langStats[lang] = {
            configuredBudget: langBudgets[lang] ?? null,
            candidateTokens: 0,
            candidateDocuments: 0,
            selectedTokens: 0,
            selectedDocuments: 0,
            overshootTokens: 0,
          };
        }
        langStats[lang].candidateTokens += tokens;
        langStats[lang].candidateDocuments++;

        const docStars = Number((doc.metadata as any)?.stars) || 0;
        const docQuality = Number((doc.metadata as any)?.qualityScore) || 50;

        let profile = repoProfiles.get(repoId);
        if (!profile) {
          const tempFilePath = path.join(tempDir, `${safeSlug}.jsonl`);
          profile = {
            repoId,
            stars: docStars,
            totalQualityScore: docQuality,
            docCount: 0,
            totalTokens: 0,
            languages: {},
            langDocs: {},
            tempFilePath,
          };
          repoProfiles.set(repoId, profile);
        } else {
          profile.stars = Math.max(profile.stars, docStars);
          profile.totalQualityScore += docQuality;
        }

        profile.docCount++;
        profile.totalTokens += tokens;
        profile.languages[lang] = (profile.languages[lang] || 0) + tokens;
        profile.langDocs[lang] = (profile.langDocs[lang] || 0) + 1;

        if (!repoStreams[safeSlug]) {
          repoStreams[safeSlug] = createWriteStream(profile.tempFilePath, { flags: 'w', encoding: 'utf-8' });
        }
        repoStreams[safeSlug].write(trimmed + '\n');
      } catch {
        // Skip malformed lines
      }
    }

    // Flush all temp repository streams
    await Promise.all(
      Object.values(repoStreams).map((s: any) => new Promise((resolve) => s.end(resolve)))
    );

    log(`  • Profiled ${repoProfiles.size.toLocaleString()} unique repositories across ${Object.keys(langStats).length} languages.`);

    // Initialize unmet language demand
    const unmetDemand: Record<string, number> = {};
    for (const [lang, budget] of Object.entries(langBudgets)) {
      unmetDemand[lang] = budget;
    }

    // Precalculate base quality score for each repository
    const baseQualityMap = new Map<string, number>();
    for (const [repoId, repo] of repoProfiles.entries()) {
      const avgQuality = repo.docCount > 0 ? repo.totalQualityScore / repo.docCount : 50;
      const docRatio = (repo.languages['Markdown'] || 0) / Math.max(1, repo.totalTokens);
      const baseQuality = (Math.log10(repo.stars + 1) * 15) + avgQuality + (docRatio * 10);
      baseQualityMap.set(repoId, baseQuality);
    }

    const calculateDynamicScore = (repo: GitHubRepoProfile) => {
      const base = baseQualityMap.get(repo.repoId) || 50;
      let demandAlignment = 0;
      for (const [lang, tokens] of Object.entries(repo.languages)) {
        const demand = unmetDemand[lang] || 0;
        const target = langBudgets[lang] || 1;
        if (demand > 0 && target > 0) {
          demandAlignment += (tokens / repo.totalTokens) * Math.min(1.0, demand / target);
        }
      }
      return base * (1 + demandAlignment * 3);
    };

    const masterWriteStream = createWriteStream(outputPath, { flags: 'w', encoding: 'utf-8' });

    log(`  • Selecting whole repositories iteratively based on dynamic demand & quality...`);

    let remainingCandidates = Array.from(repoProfiles.values());
    let selectedReposCount = 0;

    while (remainingCandidates.length > 0) {
      if (overallGithubBudget !== null && selectedTokens >= overallGithubBudget) {
        break;
      }

      // Find the repository with highest current dynamic priority score
      let bestIdx = 0;
      let bestScore = -Infinity;

      for (let i = 0; i < remainingCandidates.length; i++) {
        const score = calculateDynamicScore(remainingCandidates[i]);
        if (score > bestScore) {
          bestScore = score;
          bestIdx = i;
        }
      }

      const [repo] = remainingCandidates.splice(bestIdx, 1);

      // Read repository file and write all its documents atomically
      if (existsSync(repo.tempFilePath)) {
        const rStream = createReadStream(repo.tempFilePath, { encoding: 'utf-8' });
        const rRl = readline.createInterface({ input: rStream, crlfDelay: Infinity });

        for await (const line of rRl) {
          const trimmed = line.trim();
          if (!trimmed) continue;
          masterWriteStream.write(trimmed + '\n');
        }

        selectedTokens += repo.totalTokens;
        selectedDocs += repo.docCount;
        selectedReposCount++;

        // Update language accounting and reduce unmet demand dynamically
        for (const [lang, tokens] of Object.entries(repo.languages)) {
          if (!langStats[lang]) {
            langStats[lang] = {
              configuredBudget: langBudgets[lang] ?? null,
              candidateTokens: 0,
              candidateDocuments: 0,
              selectedTokens: 0,
              selectedDocuments: 0,
              overshootTokens: 0,
            };
          }
          langStats[lang].selectedTokens += tokens;
          langStats[lang].selectedDocuments += (repo.langDocs[lang] || 0);

          if (unmetDemand[lang] !== undefined) {
            unmetDemand[lang] = Math.max(0, unmetDemand[lang] - tokens);
          }
        }
      }
    }

    masterWriteStream.end();
    await new Promise<void>((resolve) => masterWriteStream.on('finish', () => resolve()));

    // Clean up temp repository directory
    try {
      await fs.rm(tempDir, { recursive: true, force: true });
    } catch {
      // Ignore cleanup error
    }

    // Calculate overshoot for configured languages
    for (const [lang, budget] of Object.entries(langBudgets)) {
      if (langStats[lang] && langStats[lang].selectedTokens > budget) {
        langStats[lang].overshootTokens = langStats[lang].selectedTokens - budget;
      }
    }

    const overshootTokens = overallGithubBudget !== null ? Math.max(0, selectedTokens - overallGithubBudget) : 0;
    log(`  ✅ Selected ${selectedReposCount.toLocaleString()} complete repositories (${selectedDocs.toLocaleString()} docs, ~${(selectedTokens / 1_000_000).toFixed(2)}M tokens, overshoot: ${overshootTokens.toLocaleString()} tokens).`);

    return {
      source: 'github',
      configuredBudget: overallGithubBudget,
      candidateTokens,
      candidateDocuments: candidateDocs,
      selectedTokens,
      selectedDocuments: selectedDocs,
      overshootTokens,
      languages: langStats,
    };
  }
}
