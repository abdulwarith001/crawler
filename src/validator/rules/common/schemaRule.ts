import { ValidationRule } from '../ruleInterface.js';
import { ValidationContext, ValidationIssue, ValidationSeverity } from '../../types/index.js';

/**
 * SchemaRule Subsystem:
 * Validates basic document schema structure (non-null object with id and source fields).
 */
export class SchemaRule implements ValidationRule {
  public readonly name = 'CommonSchemaRule';
  public readonly severity = ValidationSeverity.ERROR;

  public validate(document: any, context: ValidationContext): ValidationIssue | null {
    if (!document || typeof document !== 'object') {
      return {
        ruleName: this.name,
        severity: this.severity,
        message: 'Document must be a valid non-null object',
      };
    }

    if (!document.id || typeof document.id !== 'string') {
      return {
        ruleName: this.name,
        severity: this.severity,
        message: 'Document is missing a valid string "id" field',
      };
    }

    const source = document.source || document.plugin || (document.type === 'book' ? 'books' : undefined);
    if (!source || typeof source !== 'string') {
      return {
        ruleName: this.name,
        severity: this.severity,
        message: 'Document is missing a valid string "source" field',
      };
    }

    return null;
  }
}
