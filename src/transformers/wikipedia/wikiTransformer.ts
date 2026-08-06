import { TransformerConfigLoader } from './config/transformerConfigLoader.js';
import { TransformerConfigInput } from './config/transformerConfig.js';
import { ArticleBuilder } from './formatting/articleBuilder.js';
import { JSONLWriter } from './storage/jsonlWriter.js';
import { TransformedWikiDoc } from './types/index.js';

export type WikiTransformerProgressCallback = (message: string) => void;

/**
 * WikiTransformer Master Orchestrator:
 * Transforms structured Stage 2 Wikipedia extraction records from output/extracted/wikipedia/
 * into LLM-ready factual training documents saved as JSONL records in output/transformed/wikipedia.jsonl.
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

    const transformedDocs: TransformedWikiDoc[] = [];

    for (const filename of rawFiles) {
      log(`Transforming extracted Wikipedia dataset: "${filename}"...\n`);

      const rawData = await writer.readExtractedDataset(filename);
      if (!rawData) {
        log(`[Skip] Could not read extracted dataset "${filename}".`);
        continue;
      }

      // Handle array of articles or single article object
      const items = Array.isArray(rawData) ? rawData : [rawData];

      for (const item of items) {
        const doc = this.articleBuilder.buildDocument(item);
        await writer.writeDocumentJSONL(doc);
        transformedDocs.push(doc);

        log(`Transformed:`);
        log(`Title: ${doc.title}`);
        log(`Included Sections: ${doc.metadata.totalSectionsIncluded}`);
        log(`Included Tables: ${doc.metadata.totalTablesIncluded}`);
        log(`Document Lines: ${doc.metadata.totalLines}`);
        log(`Estimated Tokens: ${doc.metadata.estimatedTokens}\n`);
        log(`Saved transformed JSONL dataset.`);
      }
    }

    return transformedDocs;
  }
}
