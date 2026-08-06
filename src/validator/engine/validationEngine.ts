import { RuleRegistry } from '../rules/ruleRegistry.js';
import { ValidationPipeline } from './validationPipeline.js';
import { ValidatorConfig } from '../config/validatorConfig.js';
import {
  ValidationContext,
  ValidationIssue,
  ValidationResult,
  ValidationSeverity,
} from '../types/index.js';

/**
 * ValidationEngine Subsystem:
 * Core universal engine that evaluates documents against context using registered rules.
 * Never contains source-specific logic.
 */
export class ValidationEngine {
  private readonly pipeline: ValidationPipeline;

  constructor(
    private readonly registry: RuleRegistry,
    private readonly config: ValidatorConfig
  ) {
    this.pipeline = new ValidationPipeline(this.registry);
  }

  /**
   * Validates a document payload against registered rules for its source.
   *
   * @param document Transformed document record
   * @param source Dataset plugin source (e.g. 'github', 'documentation', 'stackoverflow', 'wikipedia')
   * @returns Structured ValidationResult object
   */
  public async validate(document: any, source: string): Promise<ValidationResult> {
    const docSource = source || document?.source || 'unknown';
    const documentId = document?.id || document?.documentId;

    const context: ValidationContext = {
      source: docSource,
      config: this.config,
      stats: {},
    };

    const rules = this.pipeline.getOrderedRules(docSource);

    const errors: string[] = [];
    const warnings: string[] = [];
    const info: string[] = [];

    for (const rule of rules) {
      try {
        const issue: ValidationIssue | null = await rule.validate(document, context);
        if (!issue) continue;

        const formattedMsg = `[${rule.name}] ${issue.message}`;
        if (issue.severity === ValidationSeverity.ERROR) {
          errors.push(formattedMsg);
        } else if (issue.severity === ValidationSeverity.WARNING) {
          warnings.push(formattedMsg);
        } else {
          info.push(formattedMsg);
        }
      } catch (err: any) {
        errors.push(`[${rule.name}] Rule execution threw error: ${err?.message || String(err)}`);
      }
    }

    // Decision Logic:
    // Document is accepted if 0 errors AND (not strictMode OR 0 warnings)
    const isAccepted = errors.length === 0 && (!this.config.strictMode || warnings.length === 0);

    return {
      accepted: isAccepted,
      documentId,
      source: docSource,
      errors,
      warnings,
      info,
    };
  }
}
