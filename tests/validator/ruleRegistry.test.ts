import { describe, it, expect } from 'vitest';
import { RuleRegistry } from '../../src/validator/rules/ruleRegistry.js';
import { ValidationRule } from '../../src/validator/rules/ruleInterface.js';
import { ValidationSeverity } from '../../src/validator/types/index.js';

describe('RuleRegistry Subsystem', () => {
  const mockCommonRule: ValidationRule = {
    name: 'CommonLengthRule',
    severity: ValidationSeverity.ERROR,
    validate: () => null,
  };

  const mockGitHubRule: ValidationRule = {
    name: 'GitHubLanguageRule',
    severity: ValidationSeverity.WARNING,
    validate: () => null,
  };

  it('should register common rules applied to all sources', () => {
    const registry = new RuleRegistry();
    registry.registerCommon(mockCommonRule);

    const rulesForDoc = registry.getRulesForSource('documentation');
    expect(rulesForDoc).toHaveLength(1);
    expect(rulesForDoc[0].name).toBe('CommonLengthRule');
  });

  it('should combine common rules and source-specific plugin rules', () => {
    const registry = new RuleRegistry();
    registry.registerCommon(mockCommonRule);
    registry.registerPlugin('github', mockGitHubRule);

    const githubRules = registry.getRulesForSource('github');
    expect(githubRules).toHaveLength(2);
    expect(githubRules.map((r) => r.name)).toEqual(['CommonLengthRule', 'GitHubLanguageRule']);

    const wikiRules = registry.getRulesForSource('wikipedia');
    expect(wikiRules).toHaveLength(1);
    expect(wikiRules[0].name).toBe('CommonLengthRule');
  });
});
