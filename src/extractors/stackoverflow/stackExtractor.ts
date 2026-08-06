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

    const datasets: ExtractedStackDataset[] = [];

    for (const filename of rawFiles) {
      log(`Loading Stack Overflow dataset: "${filename}"...\n`);

      const rawData = await storage.readRawDataset(filename);
      if (!rawData) {
        log(`[Skip] Could not read dataset file "${filename}".`);
        continue;
      }

      // Handle items array from Stack Exchange API or array/object files
      const rawQuestions = Array.isArray(rawData)
        ? rawData
        : Array.isArray(rawData.items)
        ? rawData.items
        : Array.isArray(rawData.questions)
        ? rawData.questions
        : [rawData];

      for (const item of rawQuestions) {
        const questionId: number = item.question_id || item.id || 0;
        const title: string = item.title || 'Stack Overflow Question';
        const body: string = item.body || '';
        const score: number = item.score || 0;
        const views: number = item.view_count || item.views || 0;
        const tags: string[] = Array.isArray(item.tags) ? item.tags : [];
        const createdAt = item.creation_date
          ? new Date(item.creation_date * 1000).toISOString()
          : item.createdAt || new Date().toISOString();

        if (!questionId) continue;

        const owner = this.qaClassifier.parseUser(item.owner);
        const { acceptedAnswer, answers, allComments } = this.qaClassifier.classifyAnswersAndComments(item);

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
        const codeBlocks: StackCodeBlock[] = [];
        codeBlocks.push(...this.codeExtractor.extractCodeBlocks(body));

        if (acceptedAnswer) {
          codeBlocks.push(...this.codeExtractor.extractCodeBlocks(acceptedAnswer.body));
        }

        for (const ans of answers) {
          codeBlocks.push(...this.codeExtractor.extractCodeBlocks(ans.body));
        }

        const dataset: ExtractedStackDataset = {
          question,
          acceptedAnswer,
          answers,
          comments: allComments,
          codeBlocks,
          metadata: {
            extractedAt: new Date().toISOString(),
            totalAnswers: (acceptedAnswer ? 1 : 0) + answers.length,
            totalComments: allComments.length,
            totalCodeBlocks: codeBlocks.length,
          },
        };

        const savedPath = await storage.saveExtractedDataset(dataset);
        datasets.push(dataset);

        log(`Detected:`);
        log(`Title: ${question.title}`);
        log(`Language: ${question.detectedLanguage}`);
        if (question.detectedFramework) log(`Framework: ${question.detectedFramework}`);
        log(`Difficulty: ${question.difficulty}`);
        log(`Question Type: ${question.questionType}`);
        log(`Answers: ${dataset.metadata.totalAnswers}`);
        log(`Comments: ${dataset.metadata.totalComments}`);
        log(`Code Blocks: ${dataset.metadata.totalCodeBlocks}\n`);
        log(`Saved extracted repository.`);
      }
    }

    return datasets;
  }
}
