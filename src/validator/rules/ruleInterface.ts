import { ValidationContext, ValidationIssue, ValidationSeverity } from '../types/index.js';

/**
 * Universal ValidationRule Interface Contract.
 * Every rule (common or plugin-specific) implements this single contract.
 */
export interface ValidationRule {
  readonly name: string;
  readonly severity: ValidationSeverity;

  validate(
    document: any,
    context: ValidationContext
  ): Promise<ValidationIssue | null> | ValidationIssue | null;
}
