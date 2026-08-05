/**
 * Generic Transformer Interface.
 *
 * Responsibility:
 * - Define the contract for single-concern data cleaning and normalization plugins.
 * - Each transformer modifies or enriches a specific field/concern within a record object.
 */
export interface Transformer<TRecord = Record<string, unknown>> {
  /** Unique human-readable name of the transformer */
  readonly name: string;

  /**
   * Transforms an input record object and returns the mutated or enriched record.
   * Transformers execute sequentially in pipeline order: Record -> T1 -> T2 -> T3 -> Output.
   *
   * @param record Current record state in the pipeline
   */
  transform(record: TRecord): Promise<TRecord> | TRecord;
}
