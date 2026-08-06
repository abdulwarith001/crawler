/**
 * SectionFilter Subsystem:
 * Evaluates extracted documentation sections and filters out navigation, sidebar,
 * footer, edit buttons, breadcrumbs, and social links.
 */
export class SectionFilter {
  private readonly excludedTypes = new Set(['navigation', 'sidebar', 'footer']);

  private readonly noiseTextPatterns = [
    /edit (this|on) (page|github)/i,
    /was this (page )?helpful\?/i,
    /copyright \d{4}/i,
    /all rights reserved/i,
    /privacy policy/i,
    /terms of service/i,
    /cookie settings/i,
  ];

  /**
   * Evaluates extracted documentation section and determines if it should be included.
   *
   * @param section Section object from ExtractedDocDataset
   * @returns boolean
   */
  public shouldIncludeSection(section: any): boolean {
    if (!section) return false;

    const type = (section.type || '').toLowerCase();
    if (this.excludedTypes.has(type)) return false;

    const text = (section.text || '').trim();
    if (!text && type !== 'example' && type !== 'tutorial') return false;

    for (const pattern of this.noiseTextPatterns) {
      if (pattern.test(text)) return false;
    }

    return true;
  }
}
