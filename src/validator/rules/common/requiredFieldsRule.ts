import { ValidationRule } from '../ruleInterface.js';
import { ValidationContext, ValidationIssue, ValidationSeverity } from '../../types/index.js';

/**
 * RequiredFieldsRule Subsystem:
 * Validates that document title and text body fields exist and are non-empty strings.
 */
export class RequiredFieldsRule implements ValidationRule {
  public readonly name = 'CommonRequiredFieldsRule';
  public readonly severity = ValidationSeverity.ERROR;

  public validate(document: any, context: ValidationContext): ValidationIssue | null {
    const title = document?.title || document?.repository || document?.name;
    const text = document?.text || document?.fullText;

    if (!title || typeof title !== 'string' || !title.trim()) {
      return {
        ruleName: this.name,
        severity: this.severity,
        message: 'Document title is missing or empty',
      };
    }

    if (!text || typeof text !== 'string' || !text.trim()) {
      return {
        ruleName: this.name,
        severity: this.severity,
        message: 'Document text body is missing or empty',
      };
    }

    return null;
  }
}
