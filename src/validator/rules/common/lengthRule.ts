import { ValidationRule } from "../ruleInterface.js";
import {
  ValidationContext,
  ValidationIssue,
  ValidationSeverity,
} from "../../types/index.js";

/**
 * LengthRule Subsystem:
 * Validates document text character length against minDocumentLength and maxDocumentLength boundaries.
 */
export class LengthRule implements ValidationRule {
  public readonly name = "CommonLengthRule";
  public readonly severity = ValidationSeverity.ERROR;

  public validate(document: any, context: ValidationContext): ValidationIssue | null {
    const text = document?.text || document?.fullText || '';
    const isBook = context.source === 'books' || document?.source === 'books' || document?.plugin === 'books' || document?.type === 'book';
    const minLength = context.config?.minDocumentLength ?? 20;
    const maxLength = isBook ? 500_000_000 : (context.config?.maxDocumentLength ?? 5_000_000);

    if (text.length < minLength) {
      return {
        ruleName: this.name,
        severity: this.severity,
        message: `Document text length (${text.length} chars) is below minimum threshold (${minLength} chars)`,
      };
    }

    if (text.length > maxLength) {
      return {
        ruleName: this.name,
        severity: this.severity,
        message: `Document text length (${text.length} chars) exceeds maximum threshold (${maxLength} chars)`,
      };
    }

    return null;
  }
}
