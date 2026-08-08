import { TransformerConfigLoader } from './config/transformerConfigLoader.js';
import { TransformerConfigInput } from './config/transformerConfig.js';
import { ArticleBuilder } from './formatting/articleBuilder.js';
import { JSONLWriter } from './storage/jsonlWriter.js';
import { TransformedWikiDoc } from './types/index.js';

export type WikiTransformerProgressCallback = (message: string) => void;

/**
 * WikiTransformer Master Orchestrator:
 * Transforms structured Stage 2 Wikipedia extraction records from output/extracted/wikipedia/
 * into LLM-ready factual training documents saved as JSONL records in output/transformed/wikipedia/{cleanSlug}.jsonl.
 */
export class WikiTransformer {
  private readonly configLoader: TransformerConfigLoader;
  private readonly articleBuilder: ArticleBuilder;

  constructor(
    customBuilder?: ArticleBuilder,
    private readonly customWriter?: JSONLWriter
  ) {
    this.configLoader = new TransformerConfigLoader();
    this.articleBuilder = customBuilder || new ArticleBuilder();
  }

  /**
   * Transforms extracted Wikipedia dataset files into TransformedWikiDoc JSONL objects.
   *
   * @param input TransformerConfigInput or undefined
   * @param onProgress Logging callback
   * @returns Array of TransformedWikiDoc objects
   */
  public async transform(
    input?: TransformerConfigInput,
    onProgress?: WikiTransformerProgressCallback
  ): Promise<TransformedWikiDoc[]> {
    const config = this.configLoader.load(input);
    const writer = this.customWriter || new JSONLWriter(config);

    const log = (msg: string) => {
      if (onProgress) onProgress(msg);
      else console.log(msg);
    };

    const rawFiles = await writer.listExtractedDatasets();
    if (rawFiles.length === 0) {
      log(`No extracted Wikipedia datasets found in "${config.inputDir}".`);
      return [];
    }

    log(`🔥 LAUNCHING STAGE 3 HIGH-THROUGHPUT WIKIPEDIA TRANSFORMER...`);
    log(`Found ${rawFiles.length} extracted dataset files in "${config.inputDir}".\n`);

    const transformedDocs: TransformedWikiDoc[] = [];
    let grandTotalDocuments = 0;

    for (const filename of rawFiles) {
      if (!config.overwrite && (await writer.isDatasetTransformed(filename))) {
        log(`  ℹ️ ["${filename}"] already transformed on disk. Skipping...`);
        continue;
      }

      let datasetCount = 0;

      await writer.streamExtractedDataset(filename, 1000, async (articlesChunk) => {
        const batchDocs: TransformedWikiDoc[] = [];

        for (const item of articlesChunk) {
          const doc = this.articleBuilder.buildDocument(item);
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
        log(`  ✅ Transformed ${datasetCount.toLocaleString()} articles from "${filename}".`);
      }
    }

    log(`\n========================================`);
    log(`  Wikipedia Transformation Summary`);
    log(`========================================`);
    log(`  Datasets Processed    : ${rawFiles.length}`);
    log(`  Transformed Documents : ${grandTotalDocuments.toLocaleString()}`);
    log(`========================================\n`);

    return transformedDocs;
  }
}
