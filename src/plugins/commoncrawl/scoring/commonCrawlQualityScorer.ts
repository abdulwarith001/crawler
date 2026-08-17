import type { CommonCrawlQualityBreakdown, CommonCrawlQualityConfig } from '../types/index.js';

export class CommonCrawlQualityScorer {
  private config: Required<CommonCrawlQualityConfig>;

  private static readonly COMMON_ENGLISH_STOPWORDS = new Set([
    'the', 'be', 'to', 'of', 'and', 'a', 'in', 'that', 'have', 'i',
    'it', 'for', 'not', 'on', 'with', 'he', 'as', 'you', 'do', 'at',
    'this', 'but', 'his', 'by', 'from', 'they', 'we', 'say', 'her', 'she',
    'or', 'an', 'will', 'my', 'one', 'all', 'would', 'there', 'their', 'what',
    'so', 'up', 'out', 'if', 'about', 'who', 'get', 'which', 'go', 'me',
    'when', 'make', 'can', 'like', 'time', 'no', 'just', 'him', 'know', 'take',
    'people', 'into', 'year', 'your', 'good', 'some', 'could', 'them', 'see', 'other',
    'than', 'then', 'now', 'look', 'only', 'come', 'its', 'over', 'think', 'also'
  ]);

  constructor(config?: Partial<CommonCrawlQualityConfig>) {
    this.config = {
      minQualityScore: config?.minQualityScore ?? 0.45,
      minDocLengthChars: config?.minDocLengthChars ?? 250,
      maxDocLengthChars: config?.maxDocLengthChars ?? 100000,
      maxLinkDensity: config?.maxLinkDensity ?? 0.35,
      maxRepetitionRatio: config?.maxRepetitionRatio ?? 0.35,
      maxBoilerplateRatio: config?.maxBoilerplateRatio ?? 0.30,
      requireEnglish: config?.requireEnglish ?? true,
      minEnglishStopwordRatio: config?.minEnglishStopwordRatio ?? 0.12,
    };
  }

  public evaluate(rawText: string, boilerplateRemoved: number = 0): CommonCrawlQualityBreakdown {
    const text = rawText.trim();
    const charLength = text.length;

    // 1. Hard Filter: Length Constraints
    if (charLength < this.config.minDocLengthChars) {
      return this.reject(0.1, `Document length (${charLength} chars) below minimum (${this.config.minDocLengthChars} chars)`);
    }
    if (charLength > this.config.maxDocLengthChars) {
      return this.reject(0.1, `Document length (${charLength} chars) exceeds maximum (${this.config.maxDocLengthChars} chars)`);
    }

    // 2. Hard Filter: Encoding / Character Corruption
    const printableChars = (text.match(/[\x20-\x7E\n\r\t\u00A0-\u024F\u0370-\u03FF\u2000-\u206F\u2070-\u209F\u20A0-\u20CF\u2100-\u214F\u2200-\u22FF]/g) || []).length;
    const printableRatio = printableChars / charLength;
    if (printableRatio < 0.80) {
      return this.reject(0.0, `Corrupted or binary character encoding (printable ratio: ${(printableRatio * 100).toFixed(1)}%)`);
    }

    // 3. Hard Filter: Link Density
    const urlMatches = text.match(/https?:\/\/[^\s)]+/g) || [];
    const totalUrlChars = urlMatches.reduce((acc, u) => acc + u.length, 0);
    const linkDensity = charLength > 0 ? totalUrlChars / charLength : 0;
    if (linkDensity > this.config.maxLinkDensity) {
      return this.reject(0.1, `Link density (${(linkDensity * 100).toFixed(1)}%) exceeds maximum (${(this.config.maxLinkDensity * 100).toFixed(1)}%)`);
    }

    // 4. Hard Filter: Repetition Loop Ratio
    const words = text.toLowerCase().replace(/[^a-z0-9\s]/g, ' ').split(/\s+/).filter(Boolean);
    const totalWords = words.length;

    if (totalWords < 30) {
      return this.reject(0.1, `Total words (${totalWords}) too low for pre-training text`);
    }

    // Measure 3-gram repetition
    const trigrams: string[] = [];
    for (let i = 0; i < words.length - 2; i++) {
      trigrams.push(`${words[i]} ${words[i + 1]} ${words[i + 2]}`);
    }
    const uniqueTrigrams = new Set(trigrams);
    const repetitionRatio = trigrams.length > 0 ? 1.0 - (uniqueTrigrams.size / trigrams.length) : 0;
    if (repetitionRatio > this.config.maxRepetitionRatio) {
      return this.reject(0.2, `Repetitive spam loop detected (3-gram repetition: ${(repetitionRatio * 100).toFixed(1)}%)`);
    }

    // 5. Hard Filter: Boilerplate Ratio
    const totalLines = text.split('\n').filter((l) => l.trim().length > 0).length + boilerplateRemoved;
    const boilerplateRatio = totalLines > 0 ? boilerplateRemoved / totalLines : 0;
    if (boilerplateRatio > this.config.maxBoilerplateRatio) {
      return this.reject(0.2, `Boilerplate ratio (${(boilerplateRatio * 100).toFixed(1)}%) exceeds maximum`);
    }

    // 6. Hard Filter: English Language Verification
    let stopWordCount = 0;
    for (const w of words) {
      if (CommonCrawlQualityScorer.COMMON_ENGLISH_STOPWORDS.has(w)) {
        stopWordCount++;
      }
    }
    const stopWordRatio = totalWords > 0 ? stopWordCount / totalWords : 0;
    if (this.config.requireEnglish && stopWordRatio < this.config.minEnglishStopwordRatio) {
      return this.reject(0.1, `Non-English or low English density text (stopword ratio: ${(stopWordRatio * 100).toFixed(1)}%, min: ${(this.config.minEnglishStopwordRatio * 100).toFixed(1)}%)`);
    }

    // --- Soft Continuous Quality Scoring ---

    // Factor A: Language & Vocabulary Quality (0.20)
    const uniqueWords = new Set(words);
    const typeTokenRatio = uniqueWords.size / totalWords;
    const languageScore = Math.min(1.0, Math.max(0.2, typeTokenRatio * 1.3));

    // Factor B: Information Density (0.20)
    // Punishes SEO spam keywords and rewards clean text flow
    const spamKeywords = /\b(buy now|cheap price|casino|viagra|click here to|discount code|subscribe now|free shipping)\b/gi;
    const spamMatches = (text.match(spamKeywords) || []).length;
    const spamPenalty = Math.min(0.6, spamMatches * 0.2);
    const informationDensityScore = Math.max(0.1, Math.min(1.0, 1.0 - spamPenalty));

    // Factor C: Structural Quality (0.20)
    // Rewards paragraphs, lists, tables, markdown headers, code blocks, or math formulas
    const paragraphs = text.split(/\n\s*\n/).filter((p) => p.trim().length > 30);
    const hasMathOrCode = /[\$\{\}\\\_\^]/.test(text) || /```|`[^`]+`|\bdef\b|\bfunction\b|\bclass\b|==|!=|=>/.test(text);
    const hasTableOrList = /^(\s*[-*+]|\s*\d+\.|\s*\|)/m.test(text);
    const paragraphScore = Math.min(1.0, paragraphs.length / 3);
    const structuralScore = Math.min(1.0, paragraphScore * 0.5 + (hasMathOrCode ? 0.3 : 0.1) + (hasTableOrList ? 0.2 : 0.1));

    // Factor D: Content Length Score (0.15)
    // Logarithmic curve rewarding 500 to 5,000 characters
    const contentLengthScore = Math.min(1.0, Math.log10(1 + charLength / 100) / Math.log10(1 + 4000 / 100));

    // Factor E: Uniqueness Score (0.15)
    const uniquenessScore = Math.min(1.0, Math.max(0.2, 1.0 - repetitionRatio));

    // Factor F: Natural Language Distribution (0.10)
    // Measures natural stop-word frequency as a soft signal (not hard rejection)
    // Natural English has ~25-45% stopwords. Code/math has ~10-25%.
    const naturalLanguageScore = Math.min(1.0, Math.max(0.3, stopWordRatio / 0.30));

    // Composite Weighted Quality Score
    const qualityScore =
      languageScore * 0.20 +
      informationDensityScore * 0.20 +
      structuralScore * 0.20 +
      contentLengthScore * 0.15 +
      uniquenessScore * 0.15 +
      naturalLanguageScore * 0.10;

    const passed = qualityScore >= this.config.minQualityScore;

    return {
      qualityScore: Number(qualityScore.toFixed(3)),
      languageScore: Number(languageScore.toFixed(3)),
      informationDensityScore: Number(informationDensityScore.toFixed(3)),
      structuralScore: Number(structuralScore.toFixed(3)),
      contentLengthScore: Number(contentLengthScore.toFixed(3)),
      uniquenessScore: Number(uniquenessScore.toFixed(3)),
      naturalLanguageScore: Number(naturalLanguageScore.toFixed(3)),
      linkDensity: Number(linkDensity.toFixed(3)),
      repetitionRatio: Number(repetitionRatio.toFixed(3)),
      boilerplateRatio: Number(boilerplateRatio.toFixed(3)),
      passed,
      rejectReason: passed ? undefined : `Quality score (${qualityScore.toFixed(3)}) below threshold (${this.config.minQualityScore})`,
    };
  }

  private reject(score: number, reason: string): CommonCrawlQualityBreakdown {
    return {
      qualityScore: score,
      languageScore: 0,
      informationDensityScore: 0,
      structuralScore: 0,
      contentLengthScore: 0,
      uniquenessScore: 0,
      naturalLanguageScore: 0,
      linkDensity: 1.0,
      repetitionRatio: 1.0,
      boilerplateRatio: 1.0,
      passed: false,
      rejectReason: reason,
    };
  }
}
