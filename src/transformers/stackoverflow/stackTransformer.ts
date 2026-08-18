import { TransformerConfigLoader } from './config/transformerConfigLoader.js';
import { TransformerConfigInput } from './config/transformerConfig.js';
import { ConversationBuilder } from './formatting/conversationBuilder.js';
import { JSONLWriter } from './storage/jsonlWriter.js';
import { TransformedStackDoc } from './types/index.js';

export type StackTransformerProgressCallback = (message: string) => void;

/**
 * StackTransformer Master Orchestrator:
 * Transforms structured Stage 2 Stack Overflow extraction records from output/extracted/stackoverflow/
 * into LLM-ready training Q&A documents saved as JSONL records in output/transformed/stackoverflow.jsonl.
 */
export class StackTransformer {
  private readonly configLoader: TransformerConfigLoader;
  private readonly conversationBuilder: ConversationBuilder;

  constructor(
    customBuilder?: ConversationBuilder,
    private readonly customWriter?: JSONLWriter
  ) {
    this.configLoader = new TransformerConfigLoader();
    this.conversationBuilder = customBuilder || new ConversationBuilder();
  }

  public async transform(
    input?: TransformerConfigInput,
    onProgress?: StackTransformerProgressCallback
  ): Promise<TransformedStackDoc[]> {
    const config = this.configLoader.load(input);
    const writer = this.customWriter || new JSONLWriter(config);

    const log = (msg: string) => {
      if (onProgress) onProgress(msg);
      else console.log(msg);
    };

    const rawFiles = await writer.listExtractedDatasets();
    if (rawFiles.length === 0) {
      log(`No extracted Stack Overflow datasets found in "${config.inputDir}".`);
      return [];
    }

    log(`🔥 LAUNCHING STAGE 3 HIGH-THROUGHPUT STACK OVERFLOW TRANSFORMER...`);
    log(`Found ${rawFiles.length} extracted dataset files in "${config.inputDir}".\n`);

    const transformedDocs: TransformedStackDoc[] = [];
    let grandTotalDocuments = 0;
    let grandTotalEstimatedTokens = 0;

    for (const filename of rawFiles) {
      if (!config.overwrite && (await writer.isDatasetTransformed(filename))) {
        log(`  ℹ️ ["${filename}"] already transformed on disk. Skipping...`);
        continue;
      }

      let datasetCount = 0;
      let datasetTokens = 0;

      await writer.streamExtractedDataset(filename, 1000, async (itemsChunk) => {
        const batchDocs: TransformedStackDoc[] = [];

        for (const item of itemsChunk) {
          const doc = this.conversationBuilder.buildDocument(item);
          batchDocs.push(doc);

          const estTokens = Math.round(doc.text.length / 4.0);
          datasetTokens += estTokens;
          grandTotalEstimatedTokens += estTokens;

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
        log(
          `  ✅ Transformed ${datasetCount.toLocaleString()} Q&A threads (~${(datasetTokens / 1_000_000).toFixed(2)}M tokens) from "${filename}".`
        );
      }
    }

    log(`\n======================================================================`);
    log(`            📊 STACK OVERFLOW TRANSFORMATION SUMMARY REPORT          `);
    log(`======================================================================`);
    log(`  Datasets Processed    : ${rawFiles.length}`);
    log(`  Transformed Documents : ${grandTotalDocuments.toLocaleString()}`);
    log(
      `  Total Estimated Tokens: ~${(grandTotalEstimatedTokens / 1_000_000).toFixed(2)} Million tokens (~${grandTotalEstimatedTokens.toLocaleString()} tokens)`
    );
    log(`  Saved Corpus Directory: "${config.outputDir}"`);
    log(`======================================================================\n`);

    return transformedDocs;
  }
}
