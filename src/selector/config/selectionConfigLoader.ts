import fs from 'node:fs';
import { SelectionConfig, SelectionConfigInput, SelectionConfigSchema } from '../types/index.js';

export class SelectionConfigLoader {
  public load(customInput?: SelectionConfigInput, configPath = 'config/selection.json'): SelectionConfig {
    let fileConfig: Record<string, any> = {};

    if (fs.existsSync(configPath)) {
      try {
        const raw = fs.readFileSync(configPath, 'utf-8');
        fileConfig = JSON.parse(raw);
      } catch (err: any) {
        throw new Error(`Failed to parse selection configuration at "${configPath}": ${err.message}`);
      }
    }

    const merged = {
      ...fileConfig,
      ...(customInput || {}),
      sourceBudgets: customInput?.sourceBudgets !== undefined
        ? customInput.sourceBudgets
        : (fileConfig.sourceBudgets || {}),
      githubLanguageBudgets: customInput?.githubLanguageBudgets !== undefined
        ? customInput.githubLanguageBudgets
        : (fileConfig.githubLanguageBudgets || {}),
    };

    return SelectionConfigSchema.parse(merged);
  }
}
