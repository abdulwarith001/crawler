import fs from 'node:fs/promises';
import { createReadStream, createWriteStream, existsSync } from 'node:fs';
import path from 'node:path';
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
    const jsonlFiles = files.filter((f) => f.endsWith('.jsonl') && f !== 'deduplicated.jsonl');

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
   * Handles Two-Tier GitHub language budgeting:
   * Tier 1: Configured language sub-budgets reserve their allocations first (soft-budget crossing rule).
   * Tier 2: Unlisted languages contribute complete documents until overall GitHub source budget is reached.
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

    // Group document lines by language in streaming memory buckets or write streams
    const tempDir = path.join(path.dirname(outputPath), '.tmp_github_lang');
    await fs.mkdir(tempDir, { recursive: true });

    const langStreams: Record<string, any> = {};
    const fileStream = createReadStream(inputPath, { encoding: 'utf-8' });
    const rl = readline.createInterface({ input: fileStream, crlfDelay: Infinity });

    for await (const line of rl) {
      const trimmed = line.trim();
      if (!trimmed) continue;

      candidateDocs++;
      try {
        const doc: CorpusDocument = JSON.parse(trimmed);
        const tokens = this.getDocTokens(doc);
        const lang = this.getDocLanguage(doc);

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

        if (!langStreams[lang]) {
          const langFilePath = path.join(tempDir, `${lang.replace(/[^a-zA-Z0-9_-]/g, '_')}.jsonl`);
          langStreams[lang] = createWriteStream(langFilePath, { flags: 'w', encoding: 'utf-8' });
        }
        langStreams[lang].write(trimmed + '\n');
      } catch {
        // Skip malformed lines
      }
    }

    // Close and wait for all temp language stream handles to finish flushing
    await Promise.all(
      Object.values(langStreams).map(
        (s) => new Promise((resolve) => s.end(resolve))
      )
    );

    const masterWriteStream = createWriteStream(outputPath, { flags: 'w', encoding: 'utf-8' });

    // Tier 1: Process Configured Languages first
    const configuredLangs = Object.keys(langBudgets);
    const unlistedLangs = Object.keys(langStats).filter((l) => !(l in langBudgets));

    // Store remaining unselected lines per configured language for deficit refill
    const unselectedLangsMap: Record<string, string[]> = {};
    let totalLanguageDeficit = 0;

    log(`  • Tier 1: Processing ${configuredLangs.length} configured GitHub language budgets...`);
    for (const lang of configuredLangs) {
      if (!langStats[lang]) {
        totalLanguageDeficit += (langBudgets[lang] || 0);
        continue;
      }
      const budget = langBudgets[lang];
      const langFilePath = path.join(tempDir, `${lang.replace(/[^a-zA-Z0-9_-]/g, '_')}.jsonl`);
      if (!existsSync(langFilePath)) {
        totalLanguageDeficit += budget;
        continue;
      }

      const lStream = createReadStream(langFilePath, { encoding: 'utf-8' });
      const lRl = readline.createInterface({ input: lStream, crlfDelay: Infinity });

      unselectedLangsMap[lang] = [];
      let langBudgetReached = false;

      for await (const line of lRl) {
        const trimmed = line.trim();
        if (!trimmed) continue;
        const doc: CorpusDocument = JSON.parse(trimmed);
        const tokens = this.getDocTokens(doc);

        if (!langBudgetReached) {
          masterWriteStream.write(trimmed + '\n');
          selectedTokens += tokens;
          selectedDocs++;
          langStats[lang].selectedTokens += tokens;
          langStats[lang].selectedDocuments++;

          if (langStats[lang].selectedTokens >= budget) {
            langBudgetReached = true;
          }
        } else {
          // Keep remaining candidate lines for surplus redistribution
          unselectedLangsMap[lang].push(trimmed);
        }
      }

      if (langStats[lang].selectedTokens < budget) {
        const deficit = budget - langStats[lang].selectedTokens;
        totalLanguageDeficit += deficit;
        langStats[lang].deficitTokens = deficit;
        log(`    ℹ️ ${lang} did not meet budget (${(langStats[lang].selectedTokens / 1_000_000).toFixed(2)}M / ${(budget / 1_000_000).toFixed(2)}M). Deficit: ${(deficit / 1_000_000).toFixed(2)}M tokens added to refill pool.`);
      }
    }

    let totalSurplusRefilledTokens = 0;

    // Tier 1.5: Deficit Surplus Redistribution Pass
    // If any language did not meet its budget, redistribute the unmet overhead across configured languages from top
    if (totalLanguageDeficit > 0) {
      log(`  • Tier 1.5: Redistributing ${(totalLanguageDeficit / 1_000_000).toFixed(2)}M unmet budget across configured languages starting from top...`);
      let remainingDeficit = totalLanguageDeficit;

      for (const lang of configuredLangs) {
        if (remainingDeficit <= 0) break;
        const remainingDocs = unselectedLangsMap[lang];
        if (!remainingDocs || remainingDocs.length === 0) continue;

        let extraSelectedForLang = 0;
        let extraDocsForLang = 0;

        while (remainingDocs.length > 0 && remainingDeficit > 0) {
          const nextLine = remainingDocs.shift()!;
          const doc: CorpusDocument = JSON.parse(nextLine);
          const tokens = this.getDocTokens(doc);

          masterWriteStream.write(nextLine + '\n');
          selectedTokens += tokens;
          selectedDocs++;
          langStats[lang].selectedTokens += tokens;
          langStats[lang].selectedDocuments++;
          extraSelectedForLang += tokens;
          extraDocsForLang++;
          remainingDeficit -= tokens; // Soft-budget: includes crossing document
        }

        if (extraDocsForLang > 0) {
          langStats[lang].absorbedSurplusTokens = (langStats[lang].absorbedSurplusTokens || 0) + extraSelectedForLang;
          langStats[lang].absorbedSurplusDocuments = (langStats[lang].absorbedSurplusDocuments || 0) + extraDocsForLang;
          totalSurplusRefilledTokens += extraSelectedForLang;
          log(`    ↪️ ${lang} absorbed +${extraDocsForLang.toLocaleString()} docs (~${(extraSelectedForLang / 1_000_000).toFixed(2)}M tokens) from deficit pool.`);
        }
      }
    }

    // Finalize overshoot metrics for configured languages
    for (const lang of configuredLangs) {
      if (langStats[lang]) {
        const budget = langBudgets[lang] || 0;
        langStats[lang].overshootTokens = Math.max(0, langStats[lang].selectedTokens - budget);
      }
    }

    // Tier 2: Unlisted Languages fill remaining GitHub budget headroom
    log(`  • Tier 2: Processing ${unlistedLangs.length} unlisted languages against overall GitHub budget...`);
    let unlistedBudgetReached = overallGithubBudget !== null && selectedTokens >= overallGithubBudget;

    for (const lang of unlistedLangs) {
      if (unlistedBudgetReached) break;
      if (!langStats[lang]) continue;
      const langFilePath = path.join(tempDir, `${lang.replace(/[^a-zA-Z0-9_-]/g, '_')}.jsonl`);
      if (!existsSync(langFilePath)) continue;

      const lStream = createReadStream(langFilePath, { encoding: 'utf-8' });
      const lRl = readline.createInterface({ input: lStream, crlfDelay: Infinity });

      for await (const line of lRl) {
        if (!line.trim()) continue;
        const doc: CorpusDocument = JSON.parse(line.trim());
        const tokens = this.getDocTokens(doc);

        // If overall GitHub budget is unconfigured, select 100%
        if (overallGithubBudget === null) {
          masterWriteStream.write(line + '\n');
          selectedTokens += tokens;
          selectedDocs++;
          langStats[lang].selectedTokens += tokens;
          langStats[lang].selectedDocuments++;
          continue;
        }

        // Soft-budget rule: keep adding until overall GitHub budget is reached, including crossing doc
        if (!unlistedBudgetReached) {
          masterWriteStream.write(line + '\n');
          selectedTokens += tokens;
          selectedDocs++;
          langStats[lang].selectedTokens += tokens;
          langStats[lang].selectedDocuments++;

          if (selectedTokens >= overallGithubBudget) {
            unlistedBudgetReached = true;
            break;
          }
        }
      }

      langStats[lang].overshootTokens = 0;
    }

    masterWriteStream.end();

    // Clean up temporary language files
    await fs.rm(tempDir, { recursive: true, force: true });

    const overshootTokens = overallGithubBudget !== null ? Math.max(0, selectedTokens - overallGithubBudget) : 0;
    log(`  ✅ Selected ${selectedDocs.toLocaleString()} / ${candidateDocs.toLocaleString()} GitHub docs (~${(selectedTokens / 1_000_000).toFixed(2)}M tokens, overshoot: ${overshootTokens.toLocaleString()} tokens).`);

    return {
      source: 'github',
      configuredBudget: overallGithubBudget,
      candidateTokens,
      candidateDocuments: candidateDocs,
      selectedTokens,
      selectedDocuments: selectedDocs,
      overshootTokens,
      totalDeficitTokens: totalLanguageDeficit,
      totalSurplusRefilledTokens,
      languages: langStats,
    };
  }
}
