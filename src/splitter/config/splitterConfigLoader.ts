import { SplitterConfig, SplitterConfigInput, SplitterConfigSchema } from './splitterConfig.js';

export class SplitterConfigLoader {
  /**
   * Loads and validates Dataset Splitter configuration.
   * Ensures ratio sum equals 1.0 (within 1e-5 tolerance).
   *
   * @param input Partial SplitterConfigInput
   * @returns Fully populated SplitterConfig object
   */
  public load(input?: SplitterConfigInput): SplitterConfig {
    const config = SplitterConfigSchema.parse(input || {});
    const ratioSum = config.trainRatio + config.validationRatio + config.testRatio;

    if (Math.abs(ratioSum - 1.0) > 1e-5) {
      throw new Error(
        `Invalid split ratios: trainRatio (${config.trainRatio}) + validationRatio (${config.validationRatio}) + testRatio (${config.testRatio}) = ${ratioSum.toFixed(4)}. Total sum must equal 1.0.`
      );
    }

    return config;
  }
}
