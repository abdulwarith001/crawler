import { DevDocsTransformerConfig, DevDocsTransformerConfigInput, DevDocsTransformerConfigSchema } from './transformerConfig.js';

export class DevDocsTransformerConfigLoader {
  public load(overrideInput?: Partial<DevDocsTransformerConfigInput>): DevDocsTransformerConfig {
    return DevDocsTransformerConfigSchema.parse(overrideInput || {});
  }
}
