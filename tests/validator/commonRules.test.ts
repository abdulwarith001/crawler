import { describe, it, expect } from 'vitest';
import { SchemaRule } from '../../src/validator/rules/common/schemaRule.js';
import { Utf8Rule } from '../../src/validator/rules/common/utf8Rule.js';
import { LengthRule } from '../../src/validator/rules/common/lengthRule.js';
import { RequiredFieldsRule } from '../../src/validator/rules/common/requiredFieldsRule.js';
import { ValidationContext } from '../../src/validator/types/index.js';

describe('Universal Common Rules Subsystem', () => {
  const dummyContext: ValidationContext = {
    source: 'github',
    config: { minDocumentLength: 20, maxDocumentLength: 2000 },
  };

  it('SchemaRule should reject missing ID or source fields', () => {
    const rule = new SchemaRule();
    expect(rule.validate(null, dummyContext)?.message).toContain('non-null object');
    expect(rule.validate({ id: '123' }, dummyContext)?.message).toContain('source');
    expect(rule.validate({ id: '123', source: 'github' }, dummyContext)).toBeNull();
  });

  it('Utf8Rule should reject text with corrupted UTF-8 replacement chars', () => {
    const rule = new Utf8Rule();
    expect(rule.validate({ text: 'Clean valid text' }, dummyContext)).toBeNull();
    expect(rule.validate({ text: 'Corrupted text \uFFFD' }, dummyContext)?.message).toContain('UTF-8');
  });

  it('LengthRule should enforce min and max character boundaries', () => {
    const rule = new LengthRule();
    expect(rule.validate({ text: 'Too short' }, dummyContext)?.message).toContain('below minimum');
    expect(rule.validate({ text: 'Valid length document text here!' }, dummyContext)).toBeNull();
  });

  it('RequiredFieldsRule should reject empty title or text body', () => {
    const rule = new RequiredFieldsRule();
    expect(rule.validate({ title: '', text: 'Valid text' }, dummyContext)?.message).toContain('title');
    expect(rule.validate({ title: 'Title', text: '   ' }, dummyContext)?.message).toContain('text body');
    expect(rule.validate({ title: 'Title', text: 'Valid text' }, dummyContext)).toBeNull();
  });
});
