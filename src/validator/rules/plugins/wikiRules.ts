import { ValidationRule } from '../ruleInterface.js';
import { ValidationContext, ValidationIssue, ValidationSeverity } from '../../types/index.js';

/**
 * WikiRedirectRule Subsystem:
 * Rejects Wikipedia redirect pages (#REDIRECT) or disambiguation articles.
 */
export class WikiRedirectRule implements ValidationRule {
  public readonly name = 'WikiRedirectRule';
  public readonly severity = ValidationSeverity.ERROR;

  public validate(document: any, context: ValidationContext): ValidationIssue | null {
    const text = (document?.text || '').trim();
    const title = (document?.title || '').toLowerCase();

    if (text.startsWith('#REDIRECT') || text.startsWith('#redirect')) {
      return {
        ruleName: this.name,
        severity: this.severity,
        message: 'Wikipedia redirect page rejected',
      };
    }

    if (title.includes('(disambiguation)') || text.includes('may refer to:')) {
      return {
        ruleName: this.name,
        severity: this.severity,
        message: 'Wikipedia disambiguation page rejected',
      };
    }

    return null;
  }
}
