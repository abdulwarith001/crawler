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

    const transformedDocs: TransformedDocument[] = [];

    for (const filename of rawFiles) {
      log(`Transforming extracted GitHub dataset: "${filename}"...\n`);

      const rawData = await writer.readExtractedDataset(filename);
      if (!rawData) {
        log(`[Skip] Could not read extracted dataset "${filename}".`);
        continue;
      }

      // Handle array of repositories or single repository object
      const repos = Array.isArray(rawData) ? rawData : [rawData];

      for (const repoItem of repos) {
        const docs = this.documentBuilder.buildDocuments(repoItem, config.maxFileSizeBytes);
        log(`Transformed repository into ${docs.length} per-file training documents:`);

        for (const doc of docs) {
          await writer.writeDocumentJSONL(doc);
          transformedDocs.push(doc);
        }

        if (docs.length > 0) {
          log(`Repository: ${docs[0].repository}`);
          log(`Total Documents Generated: ${docs.length}\n`);
        }
      }
    }

    return transformedDocs;
  }
}
