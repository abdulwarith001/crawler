import { AdapterRegistry } from '../adapters/adapterRegistry.js';
import { CorpusDocument, CorpusDocumentSchema } from '../types/index.js';
import { CorpusConfig } from '../config/corpusConfig.js';

export interface CorpusEngineMetrics {
  totalRecordsRead: number;
  totalDocumentsConverted: number;
  totalRecordsSkipped: number;
  perPluginCount: Record<string, number>;
}

export type CorpusProgressCallback = (message: string) => void;

/**
 * CorpusEngine Subsystem:
 * Core engine that maps raw validated records to universal CorpusDocument objects using registered adapters.
 * Never stops the build on a single bad document.
 */
export class CorpusEngine {
  constructor(
    private readonly registry: AdapterRegistry,
    private readonly config: CorpusConfig
  ) {}

  /**
   * Transforms a batch of raw records from a dataset source using registered adapters.
   *
   * @param rawRecords Array of raw validated records
   * @param defaultPlugin Fallback plugin name
   * @param onLog Progress callback for warnings/info
   * @returns Object containing converted CorpusDocument array and batch statistics
   */
  public transformBatch(
    rawRecords: any[],
    defaultPlugin: string,
    onLog?: CorpusProgressCallback
  ): { documents: CorpusDocument[]; convertedCount: number; skippedCount: number } {
    const documents: CorpusDocument[] = [];
    let convertedCount = 0;
    let skippedCount = 0;

    for (const record of rawRecords) {
      if (!record || typeof record !== 'object') {
        skippedCount++;
        continue;
      }

      try {
        const adapter =
          this.registry.selectAdapter(record) ||
          this.registry.getAdapterForPlugin(defaultPlugin);

        if (!adapter) {
          if (onLog) onLog(`[Skip] No supporting adapter found for record in "${defaultPlugin}".`);
          skippedCount++;
          continue;
        }

        const rawConverted = adapter.transform(record);
        const validatedDoc = CorpusDocumentSchema.parse(rawConverted);

        documents.push(validatedDoc);
        convertedCount++;
      } catch (err: any) {
        skippedCount++;
        if (onLog) onLog(`[Skip] Conversion failed for record in "${defaultPlugin}": ${err?.message || String(err)}`);
      }
    }

    return { documents, convertedCount, skippedCount };
  }
}
