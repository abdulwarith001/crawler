/**
 * WikiFilter Subsystem:
 * Strips citation brackets ([1], [citation needed]), edit links ([edit]), coordinates,
 * and filters out reference/external link sections.
 */
export class WikiFilter {
  private readonly noiseSectionTitles = [
    'references',
    'see also',
    'external links',
    'further reading',
    'notes',
    'citations',
    'categories',
    'navigation menu',
    'sources',
  ];

  private readonly citationPatterns = [
    /\[\d+\]/g,                         // Matches [1], [24]
    /\[citation needed\]/gi,            // Matches [citation needed]
    /\[note \d+\]/gi,                   // Matches [note 1]
    /\[edit\]/gi,                       // Matches [edit]
    /\bCoordinates:\s*[\d.°′″NWSE\s,;-]+/gi, // Matches lat/long coordinates
  ];

  /**
   * Cleans text by stripping citation brackets, edit links, and coordinate noise.
   *
   * @param rawText Input raw text string
   * @returns Sanitized clean text string
   */
  public sanitizeText(rawText?: string): string {
    if (!rawText || typeof rawText !== 'string') return '';

    let cleaned = rawText;
    for (const pattern of this.citationPatterns) {
      cleaned = cleaned.replace(pattern, '');
    }

    return cleaned
      .replace(/[ \t]{2,}/g, ' ')
      .replace(/\s+([.,;:!?])/g, '$1')
      .replace(/\n{3,}/g, '\n\n')
      .trim();
  }

  /**
   * Evaluates if a section heading should be included. Rejects "References", "External links", etc.
   *
   * @param title Section title string
   * @returns Boolean true if section should be included
   */
  public shouldIncludeSection(title?: string): boolean {
    if (!title || typeof title !== 'string') return true;

    const normalized = title.trim().toLowerCase();
    return !this.noiseSectionTitles.some((noise) => normalized === noise || normalized.includes(noise));
  }
}
