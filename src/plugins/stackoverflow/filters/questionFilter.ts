import { StackQuestion } from '../types/index.js';

export interface QuestionFilterOptions {
  minScore?: number;
  acceptedAnswersOnly?: boolean;
}

export class QuestionFilter {
  /**
   * Enforces strict quality and answer criteria for Stack Overflow questions.
   *
   * A question is valid ONLY IF:
   * 1. question.score >= minScore
   * 2. question.answers is non-empty (at least one answer)
   * 3. If acceptedAnswersOnly is true: at least one answer in answers has is_accepted === true
   */
  public static isValid(question: StackQuestion, options: QuestionFilterOptions = {}): boolean {
    const minScore = options.minScore ?? 0;
    const acceptedAnswersOnly = options.acceptedAnswersOnly ?? false;

    if (!question || typeof question.score !== 'number') {
      return false;
    }

    if (question.score < minScore) {
      return false;
    }

    if (!Array.isArray(question.answers) || question.answers.length === 0) {
      return false;
    }

    if (acceptedAnswersOnly) {
      const hasAccepted = question.answers.some((a) => a && a.is_accepted === true);
      if (!hasAccepted) {
        return false;
      }
    }

    return true;
  }
}
