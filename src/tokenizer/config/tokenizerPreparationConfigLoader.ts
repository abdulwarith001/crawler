import fs from 'node:fs/promises';
import path from 'node:path';
import { TokenizerPreparationConfig, TokenizerPreparationConfigSchema } from './tokenizerPreparationConfig.js';

export class TokenizerPreparationConfigLoader {
  public static async load(configPath = 'config/tokenizer_preparation.json'): Promise<TokenizerPreparationConfig> {
    try {
      const resolvedPath = path.resolve(process.cwd(), configPath);
      const rawContent = await fs.readFile(resolvedPath, 'utf-8');
      const parsed = JSON.parse(rawContent);
      return TokenizerPreparationConfigSchema.parse(parsed);
    } catch {
      // Return defaults if file not found or invalid
      return TokenizerPreparationConfigSchema.parse({});
    }
  }
}
