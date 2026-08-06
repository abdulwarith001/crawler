import { ValidationRule } from '../ruleInterface.js';
import { ValidationContext, ValidationIssue, ValidationSeverity } from '../../types/index.js';

/**
 * Utf8Rule Subsystem:
 * Validates text encoding, checking for replacement characters (\uFFFD) and unprintable binary codes.
 */
export class Utf8Rule implements ValidationRule {
  public readonly name = 'CommonUtf8Rule';
  public readonly severity = ValidationSeverity.ERROR;

  public validate(document: any, context: ValidationContext): ValidationIssue | null {
    const text = document?.text;
    if (typeof text !== 'string') return null;

    if (text.includes('\uFFFD') || /[\x00-\x08\x0E-\x1F]/.test(text)) {
      return {
        ruleName: this.name,
        severity: this.severity,
        message: 'Document contains corrupted UTF-8 encoding or unprintable binary characters',
      };
    }

    return null;
  }
}
