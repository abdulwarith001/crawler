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

  /**
   * Transforms extracted Stack Overflow dataset files into TransformedStackDoc JSONL objects.
   *
   * @param input TransformerConfigInput or undefined
   * @param onProgress Logging callback
   * @returns Array of TransformedStackDoc objects
   */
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

    const transformedDocs: TransformedStackDoc[] = [];

    for (const filename of rawFiles) {
      log(`Transforming extracted Stack Overflow dataset: "${filename}"...\n`);

      const rawData = await writer.readExtractedDataset(filename);
      if (!rawData) {
        log(`[Skip] Could not read extracted dataset "${filename}".`);
        continue;
      }

      // Handle array of questions or single question object
      const items = Array.isArray(rawData)
        ? rawData
        : Array.isArray(rawData.questions)
        ? rawData.questions
        : [rawData];

      for (const item of items) {
        const doc = this.conversationBuilder.buildDocument(item);
        await writer.writeDocumentJSONL(doc);
        transformedDocs.push(doc);

        log(`Transformed:`);
        log(`Title: ${doc.title}`);
        log(`Tags: ${doc.tags.join(', ')}`);
        log(`Answers Included: ${doc.metadata.totalAnswersIncluded}`);
        log(`Code Blocks Included: ${doc.metadata.totalCodeBlocksIncluded}`);
        log(`Document Lines: ${doc.metadata.totalLines}`);
        log(`Estimated Tokens: ${doc.metadata.estimatedTokens}\n`);
        log(`Saved transformed JSONL dataset.`);
      }
    }

    return transformedDocs;
  }
}
