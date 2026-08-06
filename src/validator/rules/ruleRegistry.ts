import { ValidationRule } from './ruleInterface.js';

/**
 * RuleRegistry Subsystem:
 * Maintains common rules and source-specific plugin rules for dynamic validation pipeline execution.
 */
export class RuleRegistry {
  private readonly commonRules: ValidationRule[] = [];
  private readonly pluginRules: Map<string, ValidationRule[]> = new Map();

  /**
   * Registers a common rule applied universally to every document.
   *
   * @param rule ValidationRule instance
   */
  public registerCommon(rule: ValidationRule): void {
    if (!rule || !rule.name) return;
    this.commonRules.push(rule);
  }

  /**
   * Registers a plugin-specific rule applied only to documents from the given source.
   *
   * @param source Plugin source name (e.g. 'github', 'documentation', 'stackoverflow', 'wikipedia')
   * @param rule ValidationRule instance
   */
  public registerPlugin(source: string, rule: ValidationRule): void {
    if (!source || !rule || !rule.name) return;

    const normalizedSource = source.toLowerCase().trim();
    if (!this.pluginRules.has(normalizedSource)) {
      this.pluginRules.set(normalizedSource, []);
    }

    this.pluginRules.get(normalizedSource)!.push(rule);
  }

  /**
   * Retrieves all applicable rules (common + plugin-specific) for a given document source.
   *
   * @param source Source plugin name
   * @returns Array of ValidationRule instances
   */
  public getRulesForSource(source: string): ValidationRule[] {
    const normalizedSource = (source || '').toLowerCase().trim();
    const sourceRules = this.pluginRules.get(normalizedSource) || [];
    return [...this.commonRules, ...sourceRules];
  }
}
