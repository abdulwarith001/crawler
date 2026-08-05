import { z } from 'zod';
import { Transformer } from '../transformers/transformer.js';
import { RecordValidator } from '../validation/schemas.js';

export interface TransformationPipelineResult<TRecord> {
  success: boolean;
  record?: TRecord;
  error?: string;
}

/**
 * TransformationPipeline responsibility:
 * Single-record processing: passes a record sequentially through an array of Transformers,
 * then validates the resulting record against an optional Zod schema.
 */
export class TransformationPipeline<TRecord = Record<string, unknown>> {
  /**
   * Processes a record through ordered transformers and validates final structure.
   *
   * @param rawRecord Input record
   * @param transformers Sequential array of transformers
   * @param schema Optional Zod schema for record validation
   */
  async processRecord(
    rawRecord: TRecord,
    transformers: Transformer<TRecord>[],
    schema?: z.ZodType<TRecord>
  ): Promise<TransformationPipelineResult<TRecord>> {
    if (!rawRecord || typeof rawRecord !== 'object') {
      return { success: false, error: 'Input record is null or non-object' };
    }

    let currentRecord: TRecord = { ...rawRecord };

    try {
      // 1. Execute transformers sequentially in pipeline order
      for (const transformer of transformers) {
        currentRecord = await transformer.transform(currentRecord);
      }

      // 2. Validate final transformed record against Zod schema if provided
      const validation = RecordValidator.validate<TRecord>(currentRecord, schema);
      if (!validation.success || !validation.data) {
        return {
          success: false,
          error: validation.error || 'Record failed post-transformation validation',
        };
      }

      return {
        success: true,
        record: validation.data,
      };
    } catch (err: unknown) {
      const errorMessage = err instanceof Error ? err.message : String(err);
      return {
        success: false,
        error: `Transformer execution error: ${errorMessage}`,
      };
    }
  }
}
