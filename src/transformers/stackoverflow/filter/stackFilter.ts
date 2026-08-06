/**
 * StackFilter Subsystem:
 * Strips platform metadata noise (vote scores, user reputation, timestamps, ads, related links)
 * and picks accepted/top answers and high-value comments.
 */
export class StackFilter {
  private readonly noisePatterns = [
    /asked \d+ (years?|months?|days?|hours?|mins?) ago/gi,
    /modified \d+ (years?|months?|days?|hours?|mins?) ago/gi,
    /viewed \d+[kM]? times/gi,
    /improve this (question|answer)/gi,
    /\b(share|follow)\b/gi,
    /edited \w+ \d+ at \d+:\d+/gi,
    /copyright \d{4}/gi,
  ];

  /**
   * Cleans text by stripping metadata noise like vote counts, user reputation, and timestamps.
   *
   * @param rawText Input raw HTML/Markdown text string
   * @returns Sanitized text string
   */
  public sanitizeText(rawText?: string): string {
    if (!rawText || typeof rawText !== 'string') return '';

    let cleaned = rawText;
    for (const pattern of this.noisePatterns) {
      cleaned = cleaned.replace(pattern, '');
    }

    return cleaned.replace(/[ \t]{2,}/g, ' ').replace(/\n{3,}/g, '\n\n').trim();
  }

  /**
   * Selects the best answer from array (accepted answer preferred, or top community answer).
   *
   * @param answers Array of StackAnswer objects
   * @returns Best StackAnswer or null
   */
  public selectBestAnswer(answers?: any[]): any | null {
    if (!answers || !Array.isArray(answers) || answers.length === 0) return null;

    const accepted = answers.find((a) => a.is_accepted === true);
    if (accepted) return accepted;

    // Fall back to top voted answer
    const sorted = [...answers].sort((a, b) => (b.score || 0) - (a.score || 0));
    return sorted[0] || null;
  }

  /**
   * Filters high-value comments, removing user profile noise.
   *
   * @param comments Array of StackComment objects
   * @returns Filtered array of comment strings
   */
  public filterComments(comments?: any[]): string[] {
    if (!comments || !Array.isArray(comments)) return [];

    const result: string[] = [];
    for (const c of comments) {
      const text = this.sanitizeText(c.body || c.text || c.content);
      if (text && text.length > 10) {
        result.push(text);
      }
    }
    return result;
  }
}
