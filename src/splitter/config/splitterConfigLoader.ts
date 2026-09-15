import fs from 'node:fs';
import { SplitterConfig, SplitterConfigInput, SplitterConfigSchema } from './splitterConfig.js';

export class SplitterConfigLoader {
  /**
   * Loads and validates Dataset Splitter configuration.
   * Ensures ratio sum equals 1.0 (within 1e-5 tolerance).
   *
   * @param input Partial SplitterConfigInput
   * @param configPath Path to config JSON
   * @returns Fully populated SplitterConfig object
   */
  public load(input?: SplitterConfigInput, configPath?: string): SplitterConfig {
    let fileConfig: Record<string, any> = {};

    if (configPath) {
      const candidatePaths = [
        configPath,
        configPath.includes('config/json/') ? configPath.replace('config/json/', 'config/') : configPath.replace('config/', 'config/json/'),
      ];

      for (const p of candidatePaths) {
        if (fs.existsSync(p)) {
          try {
            const raw = fs.readFileSync(p, 'utf-8');
            fileConfig = JSON.parse(raw);
            break;
          } catch {
            // Fallback
          }
        }
      }
    }

    const merged = {
      ...fileConfig,
      ...(input || {}),
    };

    const config = SplitterConfigSchema.parse(merged);
    const ratioSum = config.trainRatio + config.validationRatio + config.testRatio;

    if (Math.abs(ratioSum - 1.0) > 1e-5) {
      throw new Error(
        `Invalid split ratios: trainRatio (${config.trainRatio}) + validationRatio (${config.validationRatio}) + testRatio (${config.testRatio}) = ${ratioSum.toFixed(4)}. Total sum must equal 1.0.`
      );
    }

    return config;
  }
}
