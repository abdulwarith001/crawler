import '../../utils/polyfill.js';
import { parentPort } from 'node:worker_threads';
import { CodeExtractor } from './classification/codeExtractor.js';
import { QAClassifier } from './classification/qaClassifier.js';
import { TopicDetector } from './classification/topicDetector.js';
import {
  ExtractedStackDataset,
  StackQuestion,
  StackCodeBlock,
} from './types/index.js';

const codeExtractor = new CodeExtractor();
const qaClassifier = new QAClassifier();
const topicDetector = new TopicDetector();

if (parentPort) {
  parentPort.on('message', (msg: { id: number; rawItem: any }) => {
    try {
      const { id, rawItem } = msg;
      const questionId: number = rawItem.question_id || rawItem.id || 0;
      if (!questionId) {
        parentPort?.postMessage({ id, status: 'skip' });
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

      const owner = qaClassifier.parseUser(rawItem.owner);
      const { acceptedAnswer, answers, allComments } = qaClassifier.classifyAnswersAndComments(rawItem);

      const detection = topicDetector.detect(tags, title, body);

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

      const questionCodeBlocks = codeExtractor.extractCodeBlocks(body);
      let answerCodeBlocks: StackCodeBlock[] = [];

      if (acceptedAnswer) {
        const blocks = codeExtractor.extractCodeBlocks(acceptedAnswer.body);
        answerCodeBlocks = answerCodeBlocks.concat(blocks);
      }

      for (const ans of answers) {
        const blocks = codeExtractor.extractCodeBlocks(ans.body);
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

      parentPort?.postMessage({ id, status: 'success', dataset });
    } catch (err: any) {
      parentPort?.postMessage({ id: msg.id, status: 'error', error: err?.message || String(err) });
    }
  });
}
