import fs from 'node:fs/promises';
import path from 'node:path';
import { TokenizerPreparationConfig, TokenizerPreparationConfigSchema } from './tokenizerPreparationConfig.js';

export class TokenizerPreparationConfigLoader {
  public static async load(configPath?: string): Promise<TokenizerPreparationConfig> {
    const candidates = configPath
      ? [
          path.resolve(process.cwd(), configPath),
          path.resolve(process.cwd(), configPath.replace('config/', 'config/json/')),
          path.resolve(process.cwd(), configPath.replace('config/json/', 'config/')),
        ]
      : [
          path.resolve(process.cwd(), 'config/json/tokenizer_preparation.json'),
          path.resolve(process.cwd(), 'config/tokenizer_preparation.json'),
        ];

    for (const p of candidates) {
      try {
        const rawContent = await fs.readFile(p, 'utf-8');
        const parsed = JSON.parse(rawContent);
        return TokenizerPreparationConfigSchema.parse(parsed);
      } catch {
        // try next candidate
      }
    }

    // Return defaults if file not found or invalid
    return TokenizerPreparationConfigSchema.parse({});
  }
}
