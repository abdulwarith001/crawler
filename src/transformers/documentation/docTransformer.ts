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

    const transformedDocs: TransformedDocDoc[] = [];

    for (const filename of rawFiles) {
      log(`Transforming extracted documentation dataset: "${filename}"...\n`);

      const rawData = await writer.readExtractedDataset(filename);
      if (!rawData) {
        log(`[Skip] Could not read extracted dataset "${filename}".`);
        continue;
      }

      // Handle array of documentation pages or single documentation page object
      const pages = Array.isArray(rawData)
        ? rawData
        : Array.isArray(rawData.pages)
        ? rawData.pages
        : [rawData];

      for (const pageItem of pages) {
        const doc = this.documentBuilder.buildDocument(pageItem);
        await writer.writeDocumentJSONL(doc);
        transformedDocs.push(doc);

        log(`Transformed:`);
        log(`Title: ${doc.title}`);
        log(`Included Sections: ${doc.metadata.totalSectionsIncluded}`);
        log(`Document Lines: ${doc.metadata.totalLines}`);
        log(`Estimated Tokens: ${doc.metadata.estimatedTokens}\n`);
        log(`Saved transformed JSONL dataset.`);
      }
    }

    return transformedDocs;
  }
}
