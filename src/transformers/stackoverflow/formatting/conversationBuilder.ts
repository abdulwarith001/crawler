import { StackFilter } from '../filter/stackFilter.js';
import { Formatter } from './formatter.js';
import { TransformedStackDoc } from '../types/index.js';

/**
 * ConversationBuilder Subsystem:
 * Assembles extracted Stack Overflow question datasets, sanitizes text using StackFilter,
 * invokes Formatter for Q&A layout styling, and computes token and line metrics.
 */
export class ConversationBuilder {
  private readonly stackFilter: StackFilter;
  private readonly formatter: Formatter;

  constructor(customFilter?: StackFilter, customFormatter?: Formatter) {
    this.stackFilter = customFilter || new StackFilter();
    this.formatter = customFormatter || new Formatter();
  }

  /**
   * Assembles an extracted Stack Overflow question dataset into a TransformedStackDoc LLM training payload.
   *
   * @param rawExtracted Extracted Stack Overflow JSON object
   * @returns TransformedStackDoc object
   */
  public buildDocument(rawExtracted: any): TransformedStackDoc {
    const questionObj = rawExtracted.question || rawExtracted;
    const questionId = questionObj.question_id || questionObj.id || rawExtracted.question_id || 'unknown';
    const rawTitle = questionObj.title || rawExtracted.title || 'Stack Overflow Question';
    const rawBody = questionObj.body || questionObj.content || rawExtracted.body || '';
    const tags: string[] = Array.isArray(questionObj.tags)
      ? questionObj.tags
      : Array.isArray(rawExtracted.tags)
      ? rawExtracted.tags
      : [];

    const title = this.stackFilter.sanitizeText(rawTitle);
    const body = this.stackFilter.sanitizeText(rawBody);

    const parts: string[] = [];

    // 1. Question Header & Body
    parts.push(this.formatter.formatQuestion(title, body, tags));

    // 2. Select Best Answer
    const answers: any[] = Array.isArray(rawExtracted.answers)
      ? rawExtracted.answers
      : Array.isArray(questionObj.answers)
      ? questionObj.answers
      : [];

    const bestAnswer = this.stackFilter.selectBestAnswer(answers);
    let totalAnswersIncluded = 0;

    if (bestAnswer) {
      totalAnswersIncluded = 1;
      const answerText = this.stackFilter.sanitizeText(bestAnswer.body || bestAnswer.content || '');
      const formattedAnswer = this.formatter.formatAnswer(answerText, bestAnswer.is_accepted === true);
      if (formattedAnswer) {
        parts.push(formattedAnswer);
      }
    }

    // 3. Code Blocks
    const codeBlocks: any[] = Array.isArray(rawExtracted.codeBlocks)
      ? rawExtracted.codeBlocks
      : Array.isArray(questionObj.codeBlocks)
      ? questionObj.codeBlocks
      : [];

    const formattedCode = this.formatter.formatCodeBlocks(codeBlocks);
    if (formattedCode) {
      parts.push(formattedCode);
    }

    // 4. Comments
    const rawComments: any[] = Array.isArray(rawExtracted.comments)
      ? rawExtracted.comments
      : Array.isArray(questionObj.comments)
      ? questionObj.comments
      : [];

    const filteredComments = this.stackFilter.filterComments(rawComments);
    const formattedComments = this.formatter.formatComments(filteredComments);
    if (formattedComments) {
      parts.push(formattedComments);
    }

    const fullText = parts.join('\n\n========================================\n\n');
    const totalLines = fullText.split('\n').length;
    const estimatedTokens = Math.ceil(fullText.length / 4);

    const id = `stack-${questionId}`;

    return {
      id,
      source: 'stackoverflow',
      questionId,
      title,
      tags,
      text: fullText,
      metadata: {
        transformedAt: new Date().toISOString(),
        totalAnswersIncluded,
        totalCodeBlocksIncluded: codeBlocks.length,
        totalLines,
        estimatedTokens,
      },
    };
  }
}
