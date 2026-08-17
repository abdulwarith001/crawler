import { DevDocsTransformerConfigLoader } from './config/transformerConfigLoader.js';
import { DevDocsTransformerConfig, DevDocsTransformerConfigInput } from './config/transformerConfig.js';
import { DevDocsDocumentBuilder } from './formatting/documentBuilder.js';
import { DevDocsJSONLWriter } from './storage/jsonlWriter.js';
import { TransformedDevDocsDocument } from './types/index.js';

export type DevDocsTransformerProgressCallback = (message: string) => void;

export class DevDocsTransformer {
  private readonly configLoader: DevDocsTransformerConfigLoader;
  private readonly documentBuilder: DevDocsDocumentBuilder;

  constructor(
    customBuilder?: DevDocsDocumentBuilder,
    private readonly customWriter?: DevDocsJSONLWriter
  ) {
    this.configLoader = new DevDocsTransformerConfigLoader();
    this.documentBuilder = customBuilder || new DevDocsDocumentBuilder();
  }

  public async transform(
    input?: DevDocsTransformerConfigInput,
    onProgress?: DevDocsTransformerProgressCallback
  ): Promise<TransformedDevDocsDocument[]> {
    const config: DevDocsTransformerConfig = this.configLoader.load(input);
    const writer = this.customWriter || new DevDocsJSONLWriter(config);

    const log = (msg: string) => {
      if (onProgress) onProgress(msg);
      else console.log(msg);
    };

    const datasetFiles = await writer.listExtractedDatasets();
    if (datasetFiles.length === 0) {
      log(`No extracted DevDocs datasets found in "${config.inputDir}".`);
      return [];
    }

    log(`🔥 Starting Stage 3 DevDocs Transformer...`);
    log(`Found ${datasetFiles.length} extracted dataset files in "${config.inputDir}".\n`);

    await writer.initOutputFile();

    const transformedDocs: TransformedDevDocsDocument[] = [];
    let grandTotalDocuments = 0;
    let grandTotalChars = 0;
    let grandTotalWords = 0;
    let grandTotalEstimatedTokens = 0;
    const techStats: Record<string, { docs: number; tokens: number }> = {};

    for (const filePath of datasetFiles) {
      try {
        const dataset = await writer.readExtractedDataset(filePath);
        const docs = this.documentBuilder.buildDocuments(dataset, config.minCharsPerArticle);

        if (docs.length > 0) {
          await writer.writeBatchJSONL(docs);

          for (const doc of docs) {
            const charCount = doc.text.length;
            const wordCount = doc.text.split(/\s+/).filter(Boolean).length;
            const tokens = doc.metadata.estimatedTokens || Math.ceil(charCount / 4);

            grandTotalChars += charCount;
            grandTotalWords += wordCount;
            grandTotalEstimatedTokens += tokens;

            const tech = doc.technology || dataset.name || dataset.slug;
            if (!techStats[tech]) {
              techStats[tech] = { docs: 0, tokens: 0 };
            }
            techStats[tech].docs++;
            techStats[tech].tokens += tokens;

            if (transformedDocs.length < 500) {
              transformedDocs.push(doc);
            }
          }

          grandTotalDocuments += docs.length;
          log(`  ✅ [${dataset.slug}] Transformed ${docs.length.toLocaleString()} documentation articles.`);
        }
      } catch (err: any) {
        log(`  ❌ Failed to transform "${filePath}": ${err?.message || String(err)}`);
      }
    }

    log(`\n======================================================================`);
    log(`                📊 DEVDOCS TRANSFORMATION SUMMARY REPORT              `);
    log(`======================================================================`);
    log(`Technology      | Transformed Docs | Est. Documentation Tokens        `);
    log(`----------------+------------------+----------------------------------`);
    for (const [tech, stats] of Object.entries(techStats)) {
      const tName = tech.slice(0, 15).padEnd(15);
      const dCount = String(stats.docs).padStart(16);
      const tTokens = `~${(stats.tokens / 1_000_000).toFixed(2)}M tokens`.padStart(32);
      log(`${tName} | ${dCount} | ${tTokens}`);
    }
    log(`----------------------------------------------------------------------`);
    log(`Datasets Processed     : ${datasetFiles.length}`);
    log(`Transformed Documents  : ${grandTotalDocuments.toLocaleString()} articles`);
    log(`Total Characters       : ${grandTotalChars.toLocaleString()} chars`);
    log(`Total Words            : ${grandTotalWords.toLocaleString()} words`);
    log(`Total Estimated Tokens : ~${(grandTotalEstimatedTokens / 1_000_000).toFixed(2)} Million tokens (~${grandTotalEstimatedTokens.toLocaleString()} tokens)`);
    log(`Output JSONL File      : "${config.outputFile}"`);
    log(`======================================================================\n`);

    return transformedDocs;
  }
}
