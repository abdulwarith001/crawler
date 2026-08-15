import { SFTSample } from '../../../sft/types.js';

export interface ScoringResult {
  score: number;
  isQualified: boolean;
  rejectionReason?: string;
}

export class GitHubScorer {
  /**
   * Computes a deterministic technical usefulness score for a candidate Q&A sample.
   */
  public scoreSample(sample: SFTSample, category: string): ScoringResult {
    const userMsg = sample.messages.find((m) => m.role === 'user')?.content || '';
    const asstMsg = sample.messages.find((m) => m.role === 'assistant')?.content || '';

    const lowerUser = userMsg.toLowerCase();
    const lowerAsst = asstMsg.toLowerCase();

    // Rejection Check 1: Acknowledgement-only or useless non-answers
    const acknowledgementOnlyPatterns = [
      /^thank you!?$/i,
      /^thanks!?$/i,
      /^\+1$/i,
      /^same here\.?$/i,
      /^me too\.?$/i,
      /^did you find a solution\??$/i,
      /^i have the same issue\.?$/i,
      /^closing/i,
      /^fixed\.?$/i,
    ];

    for (const pattern of acknowledgementOnlyPatterns) {
      if (pattern.test(asstMsg.trim())) {
        return { score: -10, isQualified: false, rejectionReason: 'acknowledgement_only' };
      }
    }

    // Rejection Check 2: Link-only answers
    const urlPattern = /https?:\/\/[^\s]+/gi;
    const textWithoutUrls = asstMsg.replace(urlPattern, '').trim();
    if (textWithoutUrls.length < 20) {
      return { score: -10, isQualified: false, rejectionReason: 'link_only_answer' };
    }

    let score = 0;

    // Positive Signal 1: Category bonus
    if (['bug_report', 'debugging', 'troubleshooting', 'configuration', 'deployment', 'api_usage'].includes(category)) {
      score += 2;
    }

    // Positive Signal 2: Diagnostic / Error keywords in user turn
    const errorKeywords = ['error', 'exception', 'stack trace', 'traceback', 'crash', 'cannot', 'can\'t', 'unable', 'failed', 'timeout', 'invalid', 'unexpected', 'broken'];
    if (errorKeywords.some((kw) => lowerUser.includes(kw))) {
      score += 2;
    }

    // Positive Signal 3: Technical response indicators (code blocks, commands, stack traces)
    if (asstMsg.includes('```') || asstMsg.includes('`') || /\b(npm|yarn|pip|docker|git|cd|sudo|import|export|const|function|def|class)\b/.test(lowerAsst)) {
      score += 3;
    }

    // Positive Signal 4: Resolution / Fix indicators
    if (
      lowerAsst.includes('fixed in') ||
      lowerAsst.includes('workaround') ||
      lowerAsst.includes('solution') ||
      lowerAsst.includes('cause of this') ||
      lowerAsst.includes('to resolve this') ||
      lowerAsst.includes('you should update') ||
      lowerAsst.includes('you need to')
    ) {
      score += 2;
    }

    // Positive Signal 5: Clarifying multi-turn interaction
    if (sample.messages.length > 2) {
      score += 2;
    }

    // Negative Penalty Checks
    if (category === 'announcement') score -= 5;
    if (category === 'social' || category === 'community') score -= 5;
    if (category === 'bot') score -= 10;

    const isQualified = score >= 3;
    return {
      score,
      isQualified,
      rejectionReason: isQualified ? undefined : 'insufficient_technical_usefulness',
    };
  }
}
