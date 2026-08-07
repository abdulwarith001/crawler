import pLimit from 'p-limit';
import os from 'node:os';
import { ExtractorConfigLoader } from './config/extractorConfigLoader.js';
import { ExtractorConfigInput } from './config/extractorConfig.js';
import { CodeExtractor } from './classification/codeExtractor.js';
import { QAClassifier } from './classification/qaClassifier.js';
import { TopicDetector } from './classification/topicDetector.js';
import { StackExtractorStorage } from './storage/stackExtractorStorage.js';
import {
  ExtractedStackDataset,
  StackQuestion,
  StackCodeBlock,
} from './types/index.js';

export type StackExtractorProgressCallback = (message: string) => void;

/**
 * StackExtractor Master Orchestrator:
 * Reads raw Stack Overflow Q&A JSON files, executes code extractors & topic detectors,
 * and exports normalized JSON records to output/extracted/stackoverflow/{question_id}.json.
 */
export class StackExtractor {
  private readonly configLoader: ExtractorConfigLoader;
  private readonly codeExtractor: CodeExtractor;
  private readonly qaClassifier: QAClassifier;
  private readonly topicDetector: TopicDetector;

  constructor(private readonly customStorage?: StackExtractorStorage) {
    this.configLoader = new ExtractorConfigLoader();
    this.codeExtractor = new CodeExtractor();
    this.qaClassifier = new QAClassifier();
    this.topicDetector = new TopicDetector();
  }

  /**
   * Extracts raw Stack Overflow datasets into structured ExtractedStackDataset JSON records.
   *
   * @param input ExtractorConfigInput or undefined
   * @param onProgress Logging callback
   * @returns Array of ExtractedStackDataset objects
   */
  public async extract(
    input?: ExtractorConfigInput,
    onProgress?: StackExtractorProgressCallback
  ): Promise<ExtractedStackDataset[]> {
    const config = this.configLoader.load(input);
    const storage = this.customStorage || new StackExtractorStorage(config);

    const log = (msg: string) => {
      if (onProgress) onProgress(msg);
      else console.log(msg);
    };

    const rawFiles = await storage.listRawDatasets();
    if (rawFiles.length === 0) {
      log(`No raw Stack Overflow datasets found in "${config.inputDir}".`);
      return [];
    }

    const cpuCount = os.cpus().length || 4;
    const isSingleFileTest = rawFiles.length === 1;
    const fileConcurrency = isSingleFileTest ? 1 : Math.min(cpuCount, rawFiles.length);

    log(`🚀 Launching Stack Overflow High-Throughput Extractor across ${fileConcurrency} CPU threads...`);

    const datasets: ExtractedStackDataset[] = [];
    let totalExtractedQuestions = 0;
    let totalCodeBlocks = 0;
    let errorCount = 0;

    const fileLimit = pLimit(fileConcurrency);
    const fileTasks = rawFiles.map((filename) =>
      fileLimit(async () => {
        log(`Loading Stack Overflow dataset: "${filename}"...\n`);

        const tagSlug = filename.replace(/\.(json|jsonl)$/i, '');
        const existingExtracted = await storage.loadExtractedQuestionIds(tagSlug);
        if (existingExtracted.size > 0) {
          log(`  ℹ️ Found ${existingExtracted.size.toLocaleString()} cached questions on disk for "${filename}". Resuming...`);
        }

        // Maximum hardware saturation: 512 concurrent question extractions per file
        const pageLimit = pLimit(isSingleFileTest ? 512 : 128);
        let fileExtractedCount = 0;
        let skippedCount = 0;
        let totalEvaluatedInFile = 0;
        let lastReportedCount = 0;
        const pageTasks: Promise<void>[] = [];

        for await (const rawItem of storage.streamPages(filename)) {
          totalEvaluatedInFile++;
          if (totalEvaluatedInFile - lastReportedCount >= 5000) {
            lastReportedCount = totalEvaluatedInFile;
            log(`  ⏳ ["${filename}"]: ${totalEvaluatedInFile.toLocaleString()} questions evaluated (${fileExtractedCount.toLocaleString()} new, ${skippedCount.toLocaleString()} cached)...`);
          }

          pageTasks.push(
            pageLimit(async () => {
              try {
                const questionId: number = rawItem.question_id || rawItem.id || 0;
                if (!questionId) return;

                if (existingExtracted.has(questionId)) {
                  skippedCount++;
                  return;
                }

                const title: string = rawItem.title || 'Stack Overflow Question';
                const body: string = rawItem.body || '';
                const score: number = rawItem.score || 0;
                const views: number = rawItem.view_count || rawItem.views || 0;
                const tags: string[] = Array.isArray(rawItem.tags) ? rawItem.tags : [];
                const createdAt = rawItem.creation_date
                  ? new Date(rawItem.creation_date * 1000).toISOString()
                  : rawItem.createdAt || new Date().toISOString();

                const owner = this.qaClassifier.parseUser(rawItem.owner);
                const { acceptedAnswer, answers, allComments } = this.qaClassifier.classifyAnswersAndComments(rawItem);

                // Detect topic, language, framework, question type & difficulty
                const detection = this.topicDetector.detect(tags, title, body);

                const question: StackQuestion = {
                  id: questionId,
                  title,
                  body,
                  score,
                  views,
                  tags,
                  owner,
                  createdAt,
                  detectedLanguage: detection.detectedLanguage,
                  detectedFramework: detection.detectedFramework,
                  questionType: detection.questionType,
                  difficulty: detection.difficulty,
                  apiLibrary: detection.apiLibrary,
                };

                // Extract code blocks from question body and all answer bodies
                const questionCodeBlocks = this.codeExtractor.extractCodeBlocks(body);
                let answerCodeBlocks: StackCodeBlock[] = [];

                if (acceptedAnswer) {
                  const blocks = this.codeExtractor.extractCodeBlocks(acceptedAnswer.body);
                  answerCodeBlocks = answerCodeBlocks.concat(blocks);
                }

                for (const ans of answers) {
                  const blocks = this.codeExtractor.extractCodeBlocks(ans.body);
                  answerCodeBlocks = answerCodeBlocks.concat(blocks);
                }

                const allCodeBlocks = questionCodeBlocks.concat(answerCodeBlocks);
                const totalAnswersCount = (acceptedAnswer ? 1 : 0) + answers.length;

                const dataset: ExtractedStackDataset = {
                  question,
                  acceptedAnswer,
                  answers,
                  comments: allComments,
                  codeBlocks: allCodeBlocks,
                  metadata: {
                    extractedAt: new Date().toISOString(),
                    totalAnswers: totalAnswersCount,
                    totalComments: allComments.length,
                    totalCodeBlocks: allCodeBlocks.length,
                  },
                };

                await storage.appendExtractedDataset(dataset, tagSlug);
                await storage.saveExtractedDataset(dataset);
                if (datasets.length < 100) {
                  datasets.push(dataset);
                }
                totalExtractedQuestions++;
                totalCodeBlocks += allCodeBlocks.length;
                fileExtractedCount++;
              } catch (itemErr: any) {
                errorCount++;
                log(`❌ [StackExtractor Error] Failed to extract question in "${filename}": ${itemErr.message || String(itemErr)}`);
              }
            })
          );

          if (pageTasks.length >= 5000) {
            await Promise.all(pageTasks.splice(0, pageTasks.length));
          }
        }

        if (pageTasks.length > 0) {
          await Promise.all(pageTasks);
        }

        log(`  ✅ Extracted ${fileExtractedCount.toLocaleString()} new questions (${skippedCount.toLocaleString()} skipped from cache) from "${filename}".\n`);
      })
    );

    await Promise.all(fileTasks);

    log(`\n========================================`);
    log(`  Stack Overflow Extraction Summary`);
    log(`========================================`);
    log(`  Raw Files Processed : ${rawFiles.length}`);
    log(`  Extracted Questions : ${totalExtractedQuestions.toLocaleString()}`);
    log(`  Total Code Blocks   : ${totalCodeBlocks.toLocaleString()}`);
    log(`  Total Errors        : ${errorCount}`);
    log(`========================================\n`);

    return datasets;
  }
}
