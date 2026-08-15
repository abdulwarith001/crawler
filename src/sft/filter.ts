import { SFTSample, SFTFilterOptions } from './types.js';

/**
 * Deterministic SFT Quality Filter.
 * Enforces strict criteria to ensure dataset quality:
 * - Prefers accepted answers or highly voted answers (score >= minAnswerScore).
 * - Rejects empty, link-only, spam, malformed, or 1-line useless answers.
 */
export class SFTQualityFilter {
  private readonly options: SFTFilterOptions;

  constructor(options?: SFTFilterOptions) {
    this.options = {
      minAnswerScore: options?.minAnswerScore ?? 2,
      acceptedAnswersOnly: options?.acceptedAnswersOnly ?? false,
      minQuestionLength: options?.minQuestionLength ?? 20,
      minAnswerLength: options?.minAnswerLength ?? 30,
    };
  }

  /**
   * Validates an SFTSample against deterministic quality rules.
   * Returns { isValid: boolean, reason?: string }.
   */
  public validateSample(sample: SFTSample): { isValid: boolean; reason?: string } {
    if (!sample || !sample.messages || sample.messages.length < 2) {
      return { isValid: false, reason: 'invalid_structure' };
    }

    const userMsg = sample.messages.find((m) => m.role === 'user')?.content.trim() || '';
    const asstMsg = sample.messages.find((m) => m.role === 'assistant')?.content.trim() || '';

    // Length checks
    if (userMsg.length < (this.options.minQuestionLength || 20)) {
      return { isValid: false, reason: 'question_too_short' };
    }

    if (asstMsg.length < (this.options.minAnswerLength || 30)) {
      return { isValid: false, reason: 'answer_too_short' };
    }

    // Metadata quality check (if metadata present)
    const isAccepted = sample.metadata?.isAccepted === true;
    const score = sample.metadata?.score ?? 0;

    if (this.options.acceptedAnswersOnly && !isAccepted) {
      return { isValid: false, reason: 'not_accepted_answer' };
    }

    if (!isAccepted && score < (this.options.minAnswerScore ?? 2)) {
      return { isValid: false, reason: 'low_answer_score' };
    }

    // Reject link-only answers: answers that contain almost exclusively a link
    const urlPattern = /https?:\/\/[^\s]+/gi;
    const textWithoutUrls = asstMsg.replace(urlPattern, '').trim();
    if (textWithoutUrls.length < 20) {
      return { isValid: false, reason: 'link_only_answer' };
    }

    // Reject common spam or useless non-answers
    const spamPatterns = [
      /^same here\.?$/i,
      /^me too\.?$/i,
      /^did you find a solution\??$/i,
      /^i have the same issue\.?$/i,
      /^\+1$/i,
      /^thanks!$/i,
      /^thank you!$/i,
      /^see link above\.?$/i,
    ];

    for (const pattern of spamPatterns) {
      if (pattern.test(asstMsg.trim())) {
        return { isValid: false, reason: 'spam_or_useless_answer' };
      }
    }

    return { isValid: true };
  }
}
