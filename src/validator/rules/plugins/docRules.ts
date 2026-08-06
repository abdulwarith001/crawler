import { ValidationRule } from '../ruleInterface.js';
import { ValidationContext, ValidationIssue, ValidationSeverity } from '../../types/index.js';

/**
 * DocNavigationRule Subsystem:
 * Rejects navigation index pages or empty table-of-contents listings.
 */
export class DocNavigationRule implements ValidationRule {
  public readonly name = 'DocNavigationRule';
  public readonly severity = ValidationSeverity.WARNING;

  public validate(document: any, context: ValidationContext): ValidationIssue | null {
    const title = (document?.title || '').toLowerCase();

    if (
      title.includes('table of contents') ||
      title === 'index' ||
      title === 'overview' ||
      title === 'navigation'
    ) {
      return {
        ruleName: this.name,
        severity: this.severity,
        message: `Documentation index/navigation page "${document?.title}" flagged`,
      };
    }

    return null;
  }
}
