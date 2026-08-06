import { describe, it, expect } from 'vitest';
import { ValidationEngine } from '../../src/validator/engine/validationEngine.js';
import { RuleRegistry } from '../../src/validator/rules/ruleRegistry.js';
import { ValidatorConfigLoader } from '../../src/validator/config/validatorConfigLoader.js';
import { SchemaRule } from '../../src/validator/rules/common/schemaRule.js';
import { RequiredFieldsRule } from '../../src/validator/rules/common/requiredFieldsRule.js';
import { LengthRule } from '../../src/validator/rules/common/lengthRule.js';
import { GitHubGeneratedCodeRule, GitHubLanguageRule } from '../../src/validator/rules/plugins/githubRules.js';

describe('ValidationEngine Subsystem', () => {
  const configLoader = new ValidatorConfigLoader();
  const config = configLoader.load({
    minDocumentLength: 20,
    allowedLanguages: ['typescript'],
  });

  const registry = new RuleRegistry();
  registry.registerCommon(new SchemaRule());
  registry.registerCommon(new RequiredFieldsRule());
  registry.registerCommon(new LengthRule());
  registry.registerPlugin('github', new GitHubGeneratedCodeRule());
  registry.registerPlugin('github', new GitHubLanguageRule());

  const engine = new ValidationEngine(registry, config);

  it('should accept clean valid documents', async () => {
    const validDoc = {
      id: 'doc-123',
      source: 'github',
      title: 'main.ts',
      text: 'export function hello() { return "World"; }',
      metadata: { language: 'typescript' },
    };

    const result = await engine.validate(validDoc, 'github');
    expect(result.accepted).toBe(true);
    expect(result.errors).toHaveLength(0);
    expect(result.warnings).toHaveLength(0);
  });

  it('should reject documents failing ERROR rules and accumulate errors', async () => {
    const minifiedDoc = {
      id: 'doc-min',
      source: 'github',
      title: 'app.min.js',
      text: 'Too short',
    };

    const result = await engine.validate(minifiedDoc, 'github');
    expect(result.accepted).toBe(false);
    expect(result.errors.length).toBeGreaterThanOrEqual(2);
  });

  it('should reject documents on WARNING when strictMode is enabled', async () => {
    const strictConfig = configLoader.load({ strictMode: true, allowedLanguages: ['python'] });
    const strictEngine = new ValidationEngine(registry, strictConfig);

    const warningDoc = {
      id: 'doc-warn',
      source: 'github',
      title: 'main.ts',
      text: 'export function hello() { return "World"; }',
      metadata: { language: 'typescript' },
    };

    const result = await strictEngine.validate(warningDoc, 'github');
    expect(result.accepted).toBe(false);
    expect(result.warnings).toHaveLength(1);
  });
});
