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
    let grandTotalDocuments = 0;

    for (const filename of rawFiles) {
      if (!config.overwrite && (await writer.isDatasetTransformed(filename))) {
        log(`  ℹ️ ["${filename}"] already transformed on disk. Skipping...`);
        continue;
      }

      let datasetCount = 0;

      await writer.streamExtractedDataset(filename, 1000, async (pagesChunk) => {
        const batchDocs: TransformedDocDoc[] = [];

        for (const pageItem of pagesChunk) {
          const doc = this.documentBuilder.buildDocument(pageItem);
          batchDocs.push(doc);

          // Keep returned array compact for test assertions while streaming disk
          if (transformedDocs.length < 500) {
            transformedDocs.push(doc);
          }

          totalSectionsIncluded += doc.metadata.totalSectionsIncluded;
          totalEstimatedTokens += doc.metadata.estimatedTokens;
        }

        if (batchDocs.length > 0) {
          await writer.writeBatchJSONL(batchDocs);
          datasetCount += batchDocs.length;
          grandTotalDocuments += batchDocs.length;

          if (datasetCount % 5000 === 0 || pagesChunk.length >= 1000) {
            log(`  ⏳ ["${filename}"]: ${datasetCount.toLocaleString()} pages transformed (${totalSectionsIncluded.toLocaleString()} sections saved)...`);
          }
        }
      });

      if (datasetCount > 0) {
        log(`  ✅ Transformed ${datasetCount.toLocaleString()} pages from "${filename}".`);
      }
    }

    log(`\n========================================`);
    log(`  Documentation Transformation Summary`);
    log(`========================================`);
    log(`  Datasets Processed    : ${rawFiles.length}`);
    log(`  Transformed Documents : ${grandTotalDocuments.toLocaleString()}`);
    log(`  Total Sections Saved  : ${totalSectionsIncluded.toLocaleString()}`);
    log(`  Estimated LLM Tokens  : ${totalEstimatedTokens.toLocaleString()}`);
    log(`========================================\n`);

    return transformedDocs;
  }
}
