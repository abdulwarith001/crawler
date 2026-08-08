import { TransformerConfigLoader } from './config/transformerConfigLoader.js';
import { TransformerConfigInput } from './config/transformerConfig.js';
import { DocumentBuilder } from './formatting/documentBuilder.js';
import { JSONLWriter } from './storage/jsonlWriter.js';
import { TransformedDocDoc } from './types/index.js';
import { DocumentQualityValidator } from './quality/documentQualityValidator.js';
import { RejectionReporter } from './storage/rejectionReporter.js';

export type DocTransformerProgressCallback = (message: string) => void;

/**
 * DocTransformer Master Orchestrator:
 * Transforms structured Stage 2 documentation extraction records from output/extracted/documentation/
 * into LLM-ready training documents saved as JSONL records in output/transformed/documentation.jsonl.
 * Enforces DocumentQualityValidator quality gates and logs rejected records to output/rejected/.
 */
export class DocTransformer {
  private readonly configLoader: TransformerConfigLoader;
  private readonly documentBuilder: DocumentBuilder;
  private readonly qualityValidator: DocumentQualityValidator;

  constructor(
    customBuilder?: DocumentBuilder,
    private readonly customWriter?: JSONLWriter,
    customQualityValidator?: DocumentQualityValidator
  ) {
    this.configLoader = new TransformerConfigLoader();
    this.documentBuilder = customBuilder || new DocumentBuilder();
    this.qualityValidator = customQualityValidator || new DocumentQualityValidator();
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
    const rejectionReporter = new RejectionReporter();
    await rejectionReporter.init();

    const log = (msg: string) => {
      if (onProgress) onProgress(msg);
      else console.log(msg);
    };

    const rawFiles = await writer.listExtractedDatasets();
    if (rawFiles.length === 0) {
      log(`No extracted documentation datasets found in "${config.inputDir}".`);
      await rejectionReporter.finalize();
      return [];
    }

    log(`🔥 LAUNCHING STAGE 3 ZERO-RAM HIGH-THROUGHPUT TRANSFORMER...`);
    log(`Found ${rawFiles.length} extracted dataset files in "${config.inputDir}".\n`);

    const transformedDocs: TransformedDocDoc[] = [];
    let totalSectionsIncluded = 0;
    let totalEstimatedTokens = 0;
    let grandTotalDocuments = 0;
    let totalRejectedCount = 0;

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

          if (!doc) {
            totalRejectedCount++;
            rejectionReporter.recordRejection({
              source: pageItem?.source || 'documentation',
              title: pageItem?.page?.title || pageItem?.title || 'Unknown',
              url: pageItem?.page?.url || pageItem?.url || '',
              reason: 'NO_STRUCTURED_CONTENT',
              sectionsFound: Array.isArray(pageItem?.sections) ? pageItem.sections.length : 0,
              sectionsAccepted: 0,
              codeBlocksFound: Array.isArray(pageItem?.codeBlocks) ? pageItem.codeBlocks.length : 0,
              timestamp: new Date().toISOString(),
            });
            continue;
          }

          const quality = this.qualityValidator.validate(doc.text, doc.metadata.totalCodeBlocksIncluded || 0);
          if (!quality.isValid) {
            totalRejectedCount++;
            rejectionReporter.recordRejection({
              source: doc.source,
              title: doc.title,
              url: doc.url,
              reason: quality.reason || 'QUALITY_GATE_REJECTED',
              sectionsFound: Array.isArray(pageItem?.sections) ? pageItem.sections.length : 0,
              sectionsAccepted: doc.metadata.totalSectionsIncluded,
              codeBlocksFound: Array.isArray(pageItem?.codeBlocks) ? pageItem.codeBlocks.length : 0,
              timestamp: new Date().toISOString(),
            });
            continue;
          }

          batchDocs.push(doc);

          if (transformedDocs.length < 500) {
            transformedDocs.push(doc);
          }

          totalSectionsIncluded += doc.metadata.totalSectionsIncluded;
          totalEstimatedTokens += doc.metadata.estimatedTokens;
        }

        if (batchDocs.length > 0) {
          await writer.writeBatchJSONL(batchDocs, filename);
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

    const rejectionReport = await rejectionReporter.finalize();

    log(`\n========================================`);
    log(`  Documentation Transformation Summary`);
    log(`========================================`);
    log(`  Datasets Processed    : ${rawFiles.length}`);
    log(`  Transformed Documents : ${grandTotalDocuments.toLocaleString()}`);
    log(`  Rejected Documents    : ${totalRejectedCount.toLocaleString()}`);
    log(`  Sections Saved        : ${totalSectionsIncluded.toLocaleString()}`);
    log(`  Estimated Tokens      : ~${totalEstimatedTokens.toLocaleString()}`);
    log(`  Rejection Report      : "${rejectionReport.rejectedFile}"`);
    log(`========================================\n`);

    return transformedDocs;
  }
}
