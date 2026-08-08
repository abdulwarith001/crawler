import { TransformerConfigLoader } from './config/transformerConfigLoader.js';
import { TransformerConfigInput } from './config/transformerConfig.js';
import { DocumentBuilder } from './formatting/documentBuilder.js';
import { JSONLWriter } from './storage/jsonlWriter.js';
import { TransformedDocDoc } from './types/index.js';

export type DocTransformerProgressCallback = (message: string) => void;

/**
 * DocTransformer Master Orchestrator:
 * Transforms structured Stage 2 documentation extraction records from output/extracted/documentation/
 * into LLM-ready training documents saved as JSONL records in output/transformed/documentation.jsonl.
 */
export class DocTransformer {
  private readonly configLoader: TransformerConfigLoader;
  private readonly documentBuilder: DocumentBuilder;

  constructor(
    customBuilder?: DocumentBuilder,
    private readonly customWriter?: JSONLWriter
  ) {
    this.configLoader = new TransformerConfigLoader();
    this.documentBuilder = customBuilder || new DocumentBuilder();
  }

  /**
   * Transforms extracted documentation dataset files into TransformedDocDoc JSONL objects.
   *
   * @param input TransformerConfigInput or undefined
   * @param onProgress Logging callback
   * @returns Array of TransformedDocDoc objects
   */
  public async transform(
    input?: TransformerConfigInput,
    onProgress?: DocTransformerProgressCallback
  ): Promise<TransformedDocDoc[]> {
    const config = this.configLoader.load(input);
    const writer = this.customWriter || new JSONLWriter(config);

    const log = (msg: string) => {
      if (onProgress) onProgress(msg);
      else console.log(msg);
    };

    const rawFiles = await writer.listExtractedDatasets();
    if (rawFiles.length === 0) {
      log(`No extracted documentation datasets found in "${config.inputDir}".`);
      return [];
    }

    log(`🔥 LAUNCHING STAGE 3 ZERO-RAM HIGH-THROUGHPUT TRANSFORMER...`);
    log(`Found ${rawFiles.length} extracted dataset files in "${config.inputDir}".\n`);

    const transformedDocs: TransformedDocDoc[] = [];
    let totalSectionsIncluded = 0;
    let totalEstimatedTokens = 0;

    for (const filename of rawFiles) {
      let datasetCount = 0;

      await writer.streamExtractedDataset(filename, 2000, async (pagesChunk) => {
        const batchDocs: TransformedDocDoc[] = [];

        for (const pageItem of pagesChunk) {
          const doc = this.documentBuilder.buildDocument(pageItem);
          batchDocs.push(doc);

          // Keep returned array compact for tests while processing stream
          if (transformedDocs.length < 500) {
            transformedDocs.push(doc);
          }

          totalSectionsIncluded += doc.metadata.totalSectionsIncluded;
          totalEstimatedTokens += doc.metadata.estimatedTokens;
        }

        if (batchDocs.length > 0) {
          await writer.writeBatchJSONL(batchDocs);
          datasetCount += batchDocs.length;
        }
      });

      log(`✅ Transformed ${datasetCount} pages from "${filename}".`);
    }

    log(`\n========================================`);
    log(`  Documentation Transformation Summary`);
    log(`========================================`);
    log(`  Datasets Processed    : ${rawFiles.length}`);
    log(`  Total Sections Saved  : ${totalSectionsIncluded}`);
    log(`  Estimated LLM Tokens  : ${totalEstimatedTokens.toLocaleString()}`);
    log(`========================================\n`);

    return transformedDocs;
  }
}
