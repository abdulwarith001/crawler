import { ValidationRule } from '../ruleInterface.js';
import { ValidationContext, ValidationIssue, ValidationSeverity } from '../../types/index.js';

/**
 * RedditQualityRule Subsystem:
 * Validates that Reddit pre-training / SFT documents meet minimum information density and composite quality standards.
 */
export class RedditQualityRule implements ValidationRule {
  public readonly name = 'RedditQualityRule';
  public readonly severity = ValidationSeverity.ERROR;

  public validate(document: any, context: ValidationContext): ValidationIssue | null {
    const source = (document?.source || document?.plugin || '').toLowerCase();
    if (source !== 'reddit') {
      return null;
    }

    const text = (document?.text || '').trim();
    if (text.length < 50) {
      return {
        ruleName: this.name,
        severity: this.severity,
        message: `Reddit document text too short (${text.length} chars, minimum 50 chars required)`,
      };
    }

    if (text.includes('[removed]') || text.includes('[deleted]')) {
      return {
        ruleName: this.name,
        severity: this.severity,
        message: 'Reddit document contains [removed] or [deleted] placeholders',
      };
    }

    const qualityScore = document.metadata?.compositeQualityScore;
    if (typeof qualityScore === 'number' && qualityScore < 0.40) {
      return {
        ruleName: this.name,
        severity: this.severity,
        message: `Reddit document quality score (${qualityScore}) below validation threshold (0.40)`,
      };
    }

    return null;
  }
}
