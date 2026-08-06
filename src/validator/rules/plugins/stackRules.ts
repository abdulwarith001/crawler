import { ValidationRule } from '../ruleInterface.js';
import { ValidationContext, ValidationIssue, ValidationSeverity } from '../../types/index.js';

/**
 * StackScoreRule Subsystem:
 * Rejects Stack Overflow threads with question/answer scores below context.config.minStackScore.
 */
export class StackScoreRule implements ValidationRule {
  public readonly name = 'StackScoreRule';
  public readonly severity = ValidationSeverity.WARNING;

  public validate(document: any, context: ValidationContext): ValidationIssue | null {
    const score = document?.metadata?.score ?? document?.score;
    if (typeof score !== 'number') return null;

    const minScore = context.config?.minStackScore ?? -5;
    if (score < minScore) {
      return {
        ruleName: this.name,
        severity: this.severity,
        message: `Stack Overflow thread score (${score}) is below minimum threshold (${minScore})`,
      };
    }

    return null;
  }
}
