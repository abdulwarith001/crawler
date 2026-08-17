import { DevDocsExtractorConfig, DevDocsExtractorConfigInput, DevDocsExtractorConfigSchema } from './extractorConfig.js';

export class DevDocsExtractorConfigLoader {
  public load(overrideInput?: Partial<DevDocsExtractorConfigInput>): DevDocsExtractorConfig {
    return DevDocsExtractorConfigSchema.parse(overrideInput || {});
  }
}
