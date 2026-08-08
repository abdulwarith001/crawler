export interface QualityCheckResult {
  isValid: boolean;
  reason?: string;
  cssDensity?: number;
  htmlDensity?: number;
  wordCount?: number;
}

/**
 * DocumentQualityValidator Subsystem:
 * Final quality gate executed on transformed documentation documents before writing to JSONL.
 * Performs statistical density checks for CSS declarations, unparsed HTML tags, and UI script loops
 * without rejecting legitimate CSS/HTML technical documentation.
 */
export class DocumentQualityValidator {
  private readonly cssRulePattern = /(?:\.[a-zA-Z0-9_-]+|#[a-zA-Z0-9_-]+|:host|:root|@supports|@media|@container|@layer|@property|@keyframes)[^{]*\{[^}]*\}/gi;
  private readonly cssPropPattern = /(?:^|\s)(?:--[\w-]+|[\w-]+)\s*:\s*(?:var\([^)]*\)|#[0-9a-f]{3,8}|rgb[a]?\([^)]*\)|[\w.-]+)(?:\s*;)?/gi;
  private readonly rawTagPattern = /<\/?[a-z][^>]*>/gi;
  private readonly scriptUIPattern = /(?:addEventListener|document\.querySelector|window\.onload)\s*\(/gi;

  /**
   * Validates transformed document text payload.
   *
   * @param text Transformed document text
   * @param totalCodeBlocks Number of valid code blocks in document
   * @returns QualityCheckResult
   */
  public validate(text: string, totalCodeBlocks = 0): QualityCheckResult {
    if (!text || !text.trim()) {
      return { isValid: false, reason: 'EMPTY_TEXT' };
    }

    const cleanText = text.replace('<|endofdoc|>', '').trim();
    if (cleanText.length < 50 && totalCodeBlocks === 0) {
      return { isValid: false, reason: 'INSUFFICIENT_LENGTH' };
    }

    const words = cleanText.split(/\s+/).filter(Boolean);
    const wordCount = words.length;
    if (wordCount < 10 && totalCodeBlocks === 0) {
      return { isValid: false, reason: 'LOW_WORD_COUNT' };
    }

    // Extract text outside fenced code blocks to evaluate prose quality separately
    const proseText = cleanText.replace(/```[\s\S]*?```/g, ' ').trim();
    const proseWords = proseText.split(/\s+/).filter(Boolean);

    // High CSS contamination check in prose
    const cssDeclarations = (proseText.match(this.cssPropPattern) || []).length;
    const cssRules = (proseText.match(this.cssRulePattern) || []).length;

    if (totalCodeBlocks === 0 && proseWords.length > 0) {
      const cssSignalCount = cssDeclarations + cssRules * 2;
      const cssDensity = cssSignalCount / proseWords.length;
      if (cssDensity > 0.35) {
        return { isValid: false, reason: 'HIGH_CSS_CONTAMINATION', cssDensity, wordCount };
      }
    }

    // Unparsed raw HTML tag contamination in prose (conservative > 0.40 threshold)
    const rawTagCount = (proseText.match(this.rawTagPattern) || []).length;
    if (totalCodeBlocks === 0 && proseWords.length > 0) {
      const htmlDensity = rawTagCount / proseWords.length;
      if (htmlDensity > 0.40) {
        return { isValid: false, reason: 'HIGH_HTML_CONTAMINATION', htmlDensity, wordCount };
      }
    }

    // Check for UI script event loop dumps in prose outside code blocks
    const scriptUIMatches = (proseText.match(this.scriptUIPattern) || []).length;
    if (scriptUIMatches > 5 && totalCodeBlocks === 0) {
      return { isValid: false, reason: 'HIGH_SCRIPT_UI_GARBAGE', wordCount };
    }

    return { isValid: true, wordCount };
  }
}
