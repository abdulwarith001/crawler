import fs from 'node:fs/promises';
import path from 'node:path';
import readline from 'node:readline';
import { createReadStream } from 'node:fs';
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

  constructor(inputConfig?: ValidatorConfigInput, customRegistry?: RuleRegistry) {
    const configLoader = new ValidatorConfigLoader();
    this.config = configLoader.load(inputConfig);
    this.registry = customRegistry || new RuleRegistry();

    // Auto-register default common rules if custom registry not provided
    if (!customRegistry) {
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

    this.registry.registerPlugin('stackoverflow', new StackScoreRule());
    this.registry.registerPlugin('stack', new StackScoreRule());

    this.registry.registerPlugin('wikipedia', new WikiRedirectRule());
    this.registry.registerPlugin('wiki', new WikiRedirectRule());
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
        for (const item of items) {
          const fullPath = path.join(dir, item.name);
          if (item.isDirectory()) {
            results.push(...(await getAllJsonlFiles(fullPath)));
          } else if (item.isFile() && item.name.endsWith('.jsonl')) {
            results.push(fullPath);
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
      const sourceName = filename.replace(/\.jsonl$/i, '').toLowerCase();

      log(`Validating transformed dataset: "${filename}" (Source: ${sourceName})...`);

      const fileContent = await fs.readFile(filePath, 'utf-8');
      const lines = fileContent.split('\n');

      const cleanPath = path.join(outDir, `${sourceName}.jsonl`);
      const rejectedPath = path.join(outDir, `rejected.jsonl`);

      const cleanHandle = await fs.open(cleanPath, 'w');
      const rejectedHandle = await fs.open(rejectedPath, 'a');

      let lineCount = 0;
      for (const line of lines) {
        if (!line || !line.trim()) continue;
        try {
          const doc = JSON.parse(line.trim());
          const docSource = doc.source || sourceName;
          const result = await this.validateDocument(doc, docSource);
          lineCount++;

          if (result.accepted) {
            await cleanHandle.write(`${JSON.stringify(doc)}\n`, null, 'utf-8');
          } else {
            const rejectedRecord = {
              documentId: doc.id,
              source: docSource,
              rejectedAt: new Date().toISOString(),
              errors: result.errors,
              documentSnippet: doc.title || doc.id,
            };
            await rejectedHandle.write(`${JSON.stringify(rejectedRecord)}\n`, null, 'utf-8');
          }
        } catch {
          // Ignore invalid JSON lines
        }
      }

      await cleanHandle.close();
      await rejectedHandle.close();

      log(`Processed ${lineCount} records in "${filename}". Exported clean records to "${cleanPath}".`);
    }

    const report = this.reporter.generateReport();
    log(`\nValidation Summary:`);
    log(`Total Documents   : ${report.totalDocuments}`);
    log(`Accepted Documents: ${report.acceptedDocuments}`);
    log(`Rejected Documents: ${report.rejectedDocuments}`);
    log(`Acceptance Rate   : ${report.acceptanceRate}\n`);

    const reportPath = await this.reporter.saveReport(this.config.reportOutputPath);
    log(`Saved validation summary report to "${reportPath}".`);

    return report;
  }
}
