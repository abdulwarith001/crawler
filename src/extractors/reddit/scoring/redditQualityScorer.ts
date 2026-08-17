import type { RawRedditSubmission, RedditQualityBreakdown, RedditQualityConfig } from '../../../plugins/reddit/types/index.js';

export class RedditQualityScorer {
  private config: Required<RedditQualityConfig>;

  constructor(config?: Partial<RedditQualityConfig>) {
    this.config = {
      minCompositeQualityScore: config?.minCompositeQualityScore ?? 0.50,
      minBodyLengthChars: config?.minBodyLengthChars ?? 60,
      maxLinkDensity: config?.maxLinkDensity ?? 0.35,
      minVocabularyDiversity: config?.minVocabularyDiversity ?? 0.30,
      weightSubstance: config?.weightSubstance ?? 0.40,
      weightLanguageFluency: config?.weightLanguageFluency ?? 0.25,
      weightInformationDensity: config?.weightInformationDensity ?? 0.20,
      weightStructure: config?.weightStructure ?? 0.10,
      weightSocialScore: config?.weightSocialScore ?? 0.05,
    };
  }

  public evaluate(thread: Partial<RawRedditSubmission>): RedditQualityBreakdown {
    const title = (thread.title || '').trim();
    const body = (thread.body || '').trim();
    const fullText = `${title}\n\n${body}`.trim();

    // 1. Hard Filter: Bot / Moderator / Auto-Disclaimers
    const botPatterns = [
      /\bI am a bot\b/i,
      /\baction was performed automatically\b/i,
      /\bplease contact the moderators\b/i,
      /\bweekly discussion thread\b/i,
      /\bdaily discussion thread\b/i,
      /\brules of the subreddit\b/i,
    ];

    if (botPatterns.some((pattern) => pattern.test(body) || pattern.test(title))) {
      return this.reject(0.0, 'Bot / AutoModerator / Scheduled sticky boilerplate');
    }

    if (thread.author?.toLowerCase().includes('bot') || thread.author?.toLowerCase() === 'automoderator') {
      return this.reject(0.0, 'Bot author');
    }

    // 2. Hard Filter: Deleted or Removed Content
    if (body === '[deleted]' || body === '[removed]' || title === '[deleted]') {
      return this.reject(0.0, 'Deleted or removed submission');
    }

    // 3. Hard Filter: Minimum Body Length
    if (body.length < this.config.minBodyLengthChars && title.length < 40) {
      return this.reject(0.1, `Body length (${body.length} chars) below minimum (${this.config.minBodyLengthChars} chars)`);
    }

    // 4. Hard Filter: Link Density
    const urlMatches = fullText.match(/https?:\/\/[^\s)]+/g) || [];
    const totalUrlChars = urlMatches.reduce((acc, u) => acc + u.length, 0);
    const linkDensity = fullText.length > 0 ? totalUrlChars / fullText.length : 0;

    if (linkDensity > this.config.maxLinkDensity) {
      return this.reject(0.1, `Link density (${(linkDensity * 100).toFixed(1)}%) exceeds maximum (${(this.config.maxLinkDensity * 100).toFixed(1)}%)`);
    }

    // 5. Length-Normalized Vocabulary Diversity
    const words = fullText.toLowerCase().replace(/[^a-z0-9\s]/g, ' ').split(/\s+/).filter((w) => w.length > 2);
    const uniqueWords = new Set(words);
    const vocabularyDiversity = words.length > 0 ? uniqueWords.size / words.length : 0;

    // Only apply TTR spam check on substantial texts (> 100 words) to avoid false positives on short valid text
    if (words.length > 100 && vocabularyDiversity < this.config.minVocabularyDiversity) {
      return this.reject(0.2, `Vocabulary diversity (${vocabularyDiversity.toFixed(2)}) indicates repetitive spam`);
    }

    // --- 5-Dimension Base Pre-Training Quality Evaluation ---

    // Dimension 1: Substance Score (0.0 to 1.0)
    // Logarithmic curve rewarding 100 to 2,000 chars of substantive natural text
    const charLength = body.length;
    const substanceScore = Math.min(1.0, Math.log10(1 + charLength / 50) / Math.log10(1 + 1800 / 50));

    // Dimension 2: Language Fluency & Inquiry Quality (0.0 to 1.0)
    // Evaluates sentence formation, question structure, and readable punctuation
    const sentences = body.split(/[.!?]+/).filter((s) => s.trim().length > 10);
    const hasPunctuation = /[.!?]/.test(body);
    const hasCapitalization = /[A-Z]/.test(body);
    const fluencyBase = (hasPunctuation ? 0.4 : 0) + (hasCapitalization ? 0.3 : 0) + Math.min(0.3, (sentences.length / 4) * 0.3);
    const languageFluencyScore = Math.min(1.0, Math.max(0.2, fluencyBase));

    // Dimension 3: Information Density (0.0 to 1.0)
    // Punishes low-effort filler ("idk", "pls help") and rewards diverse domain vocabulary
    const lowEffortKeywords = /\b(idk|lol|lmao|pls help|urgent|someone help|smh|tbh)\b/gi;
    const fillerMatches = (fullText.match(lowEffortKeywords) || []).length;
    const fillerPenalty = Math.min(0.5, fillerMatches * 0.15);
    const informationDensityScore = Math.max(0.1, Math.min(1.0, vocabularyDiversity * 1.2 - fillerPenalty));

    // Dimension 4: Document Structure (0.0 to 1.0)
    // Rewards structured paragraphs, line breaks, code blocks, or lists
    const paragraphs = body.split(/\n\s*\n/).filter((p) => p.trim().length > 30);
    const hasListsOrCode = /^(\s*[-*+]|\s*\d+\.|\s*`{3})/m.test(body);
    const structureScore = Math.min(1.0, (paragraphs.length >= 2 ? 0.6 : 0.3) + (hasListsOrCode ? 0.4 : 0.1));

    // Dimension 5: Social Signal (0.0 to 1.0)
    // Logarithmic score representation: 10 upvotes = ~0.33, 100 upvotes = ~0.66, 1,000+ = 1.0
    const rawScore = Math.max(0, thread.score || 0);
    const socialScore = Math.min(1.0, Math.log10(1 + rawScore) / 3.0);

    // Composite Weighted Quality Score
    const compositeScore =
      substanceScore * this.config.weightSubstance +
      languageFluencyScore * this.config.weightLanguageFluency +
      informationDensityScore * this.config.weightInformationDensity +
      structureScore * this.config.weightStructure +
      socialScore * this.config.weightSocialScore;

    const passed = compositeScore >= this.config.minCompositeQualityScore;

    return {
      compositeScore: Number(compositeScore.toFixed(3)),
      substanceScore: Number(substanceScore.toFixed(3)),
      languageFluencyScore: Number(languageFluencyScore.toFixed(3)),
      informationDensityScore: Number(informationDensityScore.toFixed(3)),
      structureScore: Number(structureScore.toFixed(3)),
      socialScore: Number(socialScore.toFixed(3)),
      linkDensity: Number(linkDensity.toFixed(3)),
      vocabularyDiversity: Number(vocabularyDiversity.toFixed(3)),
      passed,
      rejectReason: passed ? undefined : `Composite score (${compositeScore.toFixed(3)}) below threshold (${this.config.minCompositeQualityScore})`,
    };
  }

  private reject(score: number, reason: string): RedditQualityBreakdown {
    return {
      compositeScore: score,
      substanceScore: 0,
      languageFluencyScore: 0,
      informationDensityScore: 0,
      structureScore: 0,
      socialScore: 0,
      linkDensity: 1.0,
      vocabularyDiversity: 0,
      passed: false,
      rejectReason: reason,
    };
  }
}
