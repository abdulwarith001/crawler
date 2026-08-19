import fs from 'node:fs/promises';
import path from 'node:path';
import readline from 'node:readline';
import { createReadStream, createWriteStream } from 'node:fs';
import { RuleRegistry } from './rules/ruleRegistry.js';
import { ValidationEngine } from './engine/validationEngine.js';
import { ValidationReporter, ValidationSummaryReport } from './reports/reporter.js';
import { ValidatorConfig, ValidatorConfigInput } from './config/validatorConfig.js';
import { ValidatorConfigLoader } from './config/validatorConfigLoader.js';
import { ValidationResult } from './types/index.js';
import { ValidationRule } from './rules/ruleInterface.js';

// Import default Common Rules
import { SchemaRule } from './rules/common/schemaRule.js';
import { Utf8Rule } from './rules/common/utf8Rule.js';
import { LengthRule } from './rules/common/lengthRule.js';
import { RequiredFieldsRule } from './rules/common/requiredFieldsRule.js';

// Import default Plugin Rules
import { GitHubGeneratedCodeRule, GitHubLanguageRule } from './rules/plugins/githubRules.js';
import { DocNavigationRule } from './rules/plugins/docRules.js';
import { StackScoreRule } from './rules/plugins/stackRules.js';
import { WikiRedirectRule } from './rules/plugins/wikiRules.js';
import { RedditQualityRule } from './rules/plugins/redditRules.js';
import { CommonCrawlQualityRule } from './rules/plugins/commonCrawlRules.js';

export type ValidatorProgressCallback = (message: string) => void;

/**
 * Universal Validator Orchestrator & Facade API:
 * Validates transformed documents across every dataset plugin before corpus building.
 */
export class Validator {
  private readonly config: ValidatorConfig;
  private readonly registry: RuleRegistry;
  private readonly engine: ValidationEngine;
  private readonly reporter: ValidationReporter;

  constructor(configInput?: ValidatorConfigInput, customRegistry?: RuleRegistry) {
    const loader = new ValidatorConfigLoader();
    this.config = loader.load(configInput);
    
    if (customRegistry) {
      this.registry = customRegistry;
    } else {
      this.registry = new RuleRegistry();
      this.registerDefaultRules();
    }

    this.engine = new ValidationEngine(this.registry, this.config);
    this.reporter = new ValidationReporter();
  }

  /**
   * Auto-registers default universal common rules and plugin-specific rules.
   */
  private registerDefaultRules(): void {
    // Common Rules
    this.registry.registerCommon(new SchemaRule());
    this.registry.registerCommon(new Utf8Rule());
    this.registry.registerCommon(new LengthRule());
    this.registry.registerCommon(new RequiredFieldsRule());

    // Plugin Rules
    this.registry.registerPlugin('github', new GitHubGeneratedCodeRule());
    this.registry.registerPlugin('github', new GitHubLanguageRule());

    this.registry.registerPlugin('documentation', new DocNavigationRule());
    this.registry.registerPlugin('doc', new DocNavigationRule());
    this.registry.registerPlugin('devdocs', new DocNavigationRule());

    this.registry.registerPlugin('stackoverflow', new StackScoreRule());
    this.registry.registerPlugin('stack', new StackScoreRule());

    this.registry.registerPlugin('wikipedia', new WikiRedirectRule());
    this.registry.registerPlugin('wiki', new WikiRedirectRule());
    this.registry.registerPlugin('wikipedia_dump', new WikiRedirectRule());

    this.registry.registerPlugin('reddit', new RedditQualityRule());

    this.registry.registerPlugin('commoncrawl', new CommonCrawlQualityRule());
    this.registry.registerPlugin('cc', new CommonCrawlQualityRule());
  }

  /**
   * Registers a universal rule applied across all sources.
   *
   * @param rule ValidationRule instance
   */
  public registerCommon(rule: ValidationRule): void {
    this.registry.registerCommon(rule);
  }

  /**
   * Registers a source-specific plugin rule.
   *
   * @param source Dataset source plugin name
   * @param rule ValidationRule instance
   */
  public registerPlugin(source: string, rule: ValidationRule): void {
    this.registry.registerPlugin(source, rule);
  }

  /**
   * Validates a single document object.
   *
   * @param document Transformed document record
   * @param source Plugin source name
   * @returns Structured ValidationResult
   */
  public async validateDocument(document: any, source: string): Promise<ValidationResult> {
    const result = await this.engine.validate(document, source);
    this.reporter.recordResult(result);
    return result;
  }

  /**
   * Validates all transformed JSONL datasets in output/transformed/.
   *
   * @param transformedDir Path to transformed datasets directory (default 'output/transformed')
   * @param validatedOutputDir Output directory for validated JSONL records
   * @param onProgress Callback for logging progress
   * @returns ValidationSummaryReport object
   */
  public async validateTransformedDatasets(
    transformedDir = 'output/transformed',
    validatedOutputDir: string | ValidatorProgressCallback = 'output/validated',
    onProgress?: ValidatorProgressCallback
  ): Promise<ValidationSummaryReport> {
    let outDir = 'output/validated';
    let callback = onProgress;

    if (typeof validatedOutputDir === 'function') {
      callback = validatedOutputDir;
    } else if (typeof validatedOutputDir === 'string') {
      outDir = validatedOutputDir;
    }

    const log = (msg: string) => {
      if (callback) callback(msg);
      else console.log(msg);
    };

    log(`Loading transformed datasets from "${transformedDir}"...`);

    const getAllJsonlFiles = async (dir: string): Promise<string[]> => {
      const results: string[] = [];
      try {
        const items = await fs.readdir(dir, { withFileTypes: true });
        const subdirs = new Set(items.filter((i) => i.isDirectory()).map((i) => i.name));

        for (const item of items) {
          if (item.name.startsWith('.') || item.name === '.ipynb_checkpoints') continue;
          const fullPath = path.join(dir, item.name);
          if (item.isDirectory()) {
            results.push(...(await getAllJsonlFiles(fullPath)));
          } else if (item.isFile() && item.name.endsWith('.jsonl') && !item.name.includes('-checkpoint')) {
            const baseName = item.name.replace(/\.jsonl$/i, '');
            // Only skip a top-level file if an exact matching subdirectory exists (e.g. documentation.jsonl when documentation/ directory exists)
            if (dir !== transformedDir || !subdirs.has(baseName)) {
              results.push(fullPath);
            }
          }
        }
      } catch {
        // ignore unreadable subdirs
      }
      return results;
    };

    const jsonlFiles = await getAllJsonlFiles(transformedDir);
    if (jsonlFiles.length === 0) {
      log(`No .jsonl transformed datasets found in "${transformedDir}".`);
      return this.reporter.generateReport();
    }

    await fs.mkdir(outDir, { recursive: true });

    for (const filePath of jsonlFiles) {
      const filename = path.basename(filePath);
      const parentSubdir = path.basename(path.dirname(filePath));
      const sourceName = parentSubdir !== path.basename(transformedDir) ? parentSubdir : filename.replace(/\.jsonl$/i, '').toLowerCase();

      log(`Validating transformed dataset: "${filename}" (Source: ${sourceName})...`);

      const cleanSubdir = path.join(outDir, sourceName);
      await fs.mkdir(cleanSubdir, { recursive: true });
      const cleanPath = path.join(cleanSubdir, filename);

      const writeStream = createWriteStream(cleanPath, { flags: 'w', encoding: 'utf-8' });
      const fileStream = createReadStream(filePath, { encoding: 'utf-8' });
      const rl = readline.createInterface({ input: fileStream, crlfDelay: Infinity });

      let lineIndex = 0;
      let validCount = 0;

      for await (const line of rl) {
        lineIndex++;
        const trimmed = line.trim();
        if (!trimmed) continue;

        try {
          const doc = JSON.parse(trimmed);
          if (doc.type === 'book' && !doc.source) {
            doc.source = 'books';
          }
          if (doc.fullText && !doc.text) {
            doc.text = doc.fullText;
          }
          const result = await this.engine.validate(doc, doc.source || sourceName);
          this.reporter.recordResult(result);

          if (result.accepted) {
            validCount++;
            writeStream.write(JSON.stringify(doc) + '\n');
          }
        } catch {
          // ignore corrupted JSON lines
        }
      }

      writeStream.end();
      log(`✅ Validated ${validCount.toLocaleString()} / ${lineIndex.toLocaleString()} records from "${filename}".`);
    }

    const summaryReport = this.reporter.generateReport();
    const reportPath = typeof this.config.reportOutputPath === 'string'
      ? this.config.reportOutputPath
      : 'output/validated/validation-report.json';
    await this.reporter.saveReport(reportPath);

    log(`\n========================================`);
    log(`  Universal Validation Summary`);
    log(`========================================`);
    log(`  Total Evaluated  : ${(summaryReport.totalDocuments || 0).toLocaleString()}`);
    log(`  Accepted / Valid : ${(summaryReport.acceptedDocuments || 0).toLocaleString()}`);
    log(`  Rejected / Failed: ${(summaryReport.rejectedDocuments || 0).toLocaleString()}`);
    log(`  Acceptance Rate  : ${summaryReport.acceptanceRate || '100%'}`);
    log(`  Report Saved To  : "${reportPath}"`);
    log(`========================================\n`);

    return summaryReport;
  }
}
