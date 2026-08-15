import { StackFilter } from '../transformers/stackoverflow/filter/stackFilter.js';
import { StackQuestion, StackAnswer } from '../plugins/stackoverflow/types/index.js';
import { SFTSample } from './types.js';

/**
 * Normalizes raw Stack Overflow Q&A records into standardized SFT conversation samples.
 * Preserves original human answers, markdown code blocks, technical terminology, and explanations.
 */
export class SFTNormalizer {
  private readonly stackFilter: StackFilter;

  constructor(customFilter?: StackFilter) {
    this.stackFilter = customFilter || new StackFilter();
  }

  /**
   * Normalizes a StackQuestion and its selected answer into an SFT sample.
   */
  public normalizeStackQuestion(question: StackQuestion, answer: StackAnswer): SFTSample | null {
    if (!question || !answer) return null;

    const rawTitle = question.title || '';
    const rawBody = question.body || '';
    const rawAnswerBody = answer.body || '';

    const cleanTitle = this.stackFilter.sanitizeText(rawTitle);
    const cleanBody = this.stackFilter.sanitizeText(rawBody);
    const cleanAnswer = this.stackFilter.sanitizeText(rawAnswerBody);

    if (!cleanTitle || !cleanAnswer) return null;

    // Assemble User Prompt (Question Title + Question Body)
    const userPrompt = cleanBody ? `${cleanTitle}\n\n${cleanBody}` : cleanTitle;

    const sampleId = `sft_so_${question.question_id}_${answer.answer_id}`;

    return {
      id: sampleId,
      source: 'stackoverflow',
      messages: [
        {
          role: 'user',
          content: userPrompt,
        },
        {
          role: 'assistant',
          content: cleanAnswer,
        },
      ],
      metadata: {
        questionId: question.question_id,
        answerId: answer.answer_id,
        isAccepted: answer.is_accepted === true,
        score: answer.score || 0,
        tags: question.tags || [],
        link: question.link || `https://stackoverflow.com/questions/${question.question_id}`,
      },
    };
  }
}
