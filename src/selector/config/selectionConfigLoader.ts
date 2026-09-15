import fs from 'node:fs';
import { SelectionConfig, SelectionConfigInput, SelectionConfigSchema } from '../types/index.js';

export class SelectionConfigLoader {
  public load(customInput?: SelectionConfigInput, configPath?: string): SelectionConfig {
    let fileConfig: Record<string, any> = {};

    const defaultPath = 'config/json/selection.json';
    const chosen = configPath || defaultPath;
    let effectivePath = chosen;
    if (!fs.existsSync(effectivePath)) {
      const alt = chosen.includes('config/json/')
        ? chosen.replace('config/json/', 'config/')
        : chosen.replace('config/', 'config/json/');
      if (fs.existsSync(alt)) {
        effectivePath = alt;
      }
    }

    if (fs.existsSync(effectivePath)) {
      try {
        const raw = fs.readFileSync(effectivePath, 'utf-8');
        fileConfig = JSON.parse(raw);
      } catch (err: any) {
        throw new Error(`Failed to parse selection configuration at "${effectivePath}": ${err.message}`);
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
