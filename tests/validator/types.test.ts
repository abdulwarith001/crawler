import { describe, it, expect } from 'vitest';
import { ValidationSeverity, ValidationResultSchema } from '../../src/validator/types/index.js';

describe('Validator Core Domain Types & Schemas', () => {
  it('should support ERROR, WARNING, and INFO validation severities', () => {
    expect(ValidationSeverity.ERROR).toBe('ERROR');
    expect(ValidationSeverity.WARNING).toBe('WARNING');
    expect(ValidationSeverity.INFO).toBe('INFO');
  });

  it('should validate structured ValidationResult schema payload for accepted documents', () => {
    const validResult = {
      accepted: true,
      documentId: 'doc-123',
      source: 'documentation',
      errors: [],
      warnings: ['Small document line count'],
      info: ['Total sections: 4'],
    };

    const parsed = ValidationResultSchema.parse(validResult);
    expect(parsed.accepted).toBe(true);
    expect(parsed.errors).toEqual([]);
    expect(parsed.warnings).toContain('Small document line count');
  });

  it('should validate structured ValidationResult schema payload for rejected documents', () => {
    const rejectedResult = {
      accepted: false,
      documentId: 'doc-456',
      source: 'github',
      errors: ['Missing body content', 'Invalid UTF-8 encoding'],
      warnings: [],
      info: [],
    };

    const parsed = ValidationResultSchema.parse(rejectedResult);
    expect(parsed.accepted).toBe(false);
    expect(parsed.errors).toHaveLength(2);
  });
});
