import { ValidationRule } from '../ruleInterface.js';
import { ValidationContext, ValidationIssue, ValidationSeverity } from '../../types/index.js';

export class CommonCrawlQualityRule implements ValidationRule {
  public readonly name = 'CommonCrawlQualityRule';
  public readonly severity = ValidationSeverity.ERROR;

  public validate(document: any, context: ValidationContext): ValidationIssue | null {
    const source = (document?.source || document?.plugin || '').toLowerCase();
    if (source !== 'commoncrawl' && source !== 'cc') {
      return null;
    }

    const text = (document?.text || '').trim();
    if (text.length < 250) {
      return {
        ruleName: this.name,
        severity: this.severity,
        message: `Common Crawl document "${document.id}" is too short (${text.length} chars, min 250)`,
      };
    }

    const qualityScore = document.qualityScore ?? document.metadata?.qualityScore;
    if (typeof qualityScore === 'number' && qualityScore < 0.45) {
      return {
        ruleName: this.name,
        severity: this.severity,
        message: `Common Crawl document "${document.id}" has quality score ${qualityScore} below minimum 0.45`,
      };
    }

    return null;
  }
}
