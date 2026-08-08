import { TransformerConfigLoader } from './config/transformerConfigLoader.js';
import { TransformerConfigInput } from './config/transformerConfig.js';
import { DocumentBuilder } from './formatting/documentBuilder.js';
import { JSONLWriter } from './storage/jsonlWriter.js';
import { TransformedDocument } from './types/index.js';

export type GitHubTransformerProgressCallback = (message: string) => void;

/**
 * GitHubTransformer Master Orchestrator:
 * Transforms structured Stage 2 GitHub extraction records from output/extracted/github/
 * into LLM-ready training documents saved as JSONL records in output/transformed/github.jsonl.
 */
export class GitHubTransformer {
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
   * Transforms extracted GitHub dataset files into TransformedDocument JSONL objects.
   *
   * @param input TransformerConfigInput or undefined
   * @param onProgress Logging callback
   * @returns Array of TransformedDocument objects
   */
  public async transform(
    input?: TransformerConfigInput,
    onProgress?: GitHubTransformerProgressCallback
  ): Promise<TransformedDocument[]> {
    const config = this.configLoader.load(input);
    const writer = this.customWriter || new JSONLWriter(config);

    const log = (msg: string) => {
      if (onProgress) onProgress(msg);
      else console.log(msg);
    };

    const rawFiles = await writer.listExtractedDatasets();
    if (rawFiles.length === 0) {
      log(`No extracted GitHub datasets found in "${config.inputDir}".`);
      return [];
    }

    log(`🔥 LAUNCHING STAGE 3 HIGH-THROUGHPUT GITHUB TRANSFORMER...`);
    log(`Found ${rawFiles.length} extracted dataset files in "${config.inputDir}".\n`);

    const transformedDocs: TransformedDocument[] = [];
    let grandTotalDocuments = 0;

    for (const filename of rawFiles) {
      if (!config.overwrite && (await writer.isDatasetTransformed(filename))) {
        log(`  ℹ️ ["${filename}"] already transformed on disk. Skipping...`);
        continue;
      }

      let datasetCount = 0;

      await writer.streamExtractedDataset(filename, 1000, async (itemsChunk) => {
        const batchDocs: TransformedDocument[] = [];

        for (const item of itemsChunk) {
          const doc = this.documentBuilder.buildDocument(item);
          batchDocs.push(doc);

          if (transformedDocs.length < 500) {
            transformedDocs.push(doc);
          }
        }

        if (batchDocs.length > 0) {
          await writer.writeBatchJSONL(batchDocs, filename);
          datasetCount += batchDocs.length;
          grandTotalDocuments += batchDocs.length;
        }
      });

      if (datasetCount > 0) {
        log(`  ✅ Transformed ${datasetCount.toLocaleString()} repos/records from "${filename}".`);
      }
    }

    log(`\n========================================`);
    log(`  GitHub Transformation Summary`);
    log(`========================================`);
    log(`  Datasets Processed    : ${rawFiles.length}`);
    log(`  Transformed Documents : ${grandTotalDocuments.toLocaleString()}`);
    log(`========================================\n`);

    return transformedDocs;
  }
}
