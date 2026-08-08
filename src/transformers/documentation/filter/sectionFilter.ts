/**
 * SectionFilter Subsystem:
 * Evaluates extracted documentation sections and filters out navigation, sidebar,
 * footer, edit buttons, breadcrumbs, CSS styling noise, analytics, and social links.
 */
export class SectionFilter {
  private readonly excludedTypes = new Set(['navigation', 'sidebar', 'footer']);

  private readonly noiseTextPatterns = [
    // Editing / feedback
    /edit (this|on) (page|github)/i,
    /was this (page )?helpful\??/i,
    /help improve (this|the) (page|documentation)/i,
    /give feedback/i,
    /report (an issue|a problem)/i,

    // Legal / site boilerplate
    /copyright\s+(?:©\s*)?\d{4}(?:[-–]\d{4})?/i,
    /all rights reserved/i,
    /privacy policy/i,
    /terms (of service|and conditions)/i,
    /cookie (policy|settings|preferences)/i,
    /manage cookie/i,
    /do not sell or share my personal information/i,

    // Navigation
    /skip to (main content|content|search|navigation)/i,
    /toggle (sidebar|navigation|menu)/i,
    /open (menu|navigation)/i,
    /close (menu|navigation)/i,
    /table of contents/i,
    /^contents?$/i,
    /^on this page$/i,
    /^in this article$/i,

    // Language / localization UI
    /remember language/i,
    /change language/i,
    /select language/i,
    /choose language/i,
    /language selector/i,

    // Search UI
    /^search$/i,
    /search documentation/i,
    /search results/i,
    /clear search/i,

    // Login/account UI
    /sign in/i,
    /log in/i,
    /sign up/i,
    /create an account/i,
    /my account/i,

    // Social/share UI
    /share (this|on)/i,
    /follow us/i,
    /subscribe to/i,
    /social media/i,

    // Common documentation UI
    /previous\s*(page|article)/i,
    /next\s*(page|article)/i,
    /back to top/i,
    /return to top/i,
    /view source/i,
    /view on github/i,
    /copy (link|url)/i,
    /copy code/i,
  ];

  // Breadcrumbs: "Home > Docs > Extensions > Web forms"
  private readonly breadcrumbPattern =
    /^(?:home|docs?|documentation|guides?|reference)(?:\s*[>\/»|]\s*[\w\s-]+){1,8}$/i;

  // Navigation link dumps: "Home | Docs | Guides | API | Blog"
  private readonly repeatedLinkPattern =
    /(?:^|\s)(?:home|docs?|documentation|guides?|reference|api|blog|about|contact)(?:\s*[|>\/»]\s*){2,}/i;

  // Navigation-only URL dumps
  private readonly navigationOnlyPattern =
    /^(?:https?:\/\/\S+\s*){1,20}$/i;

  // CSS Block and Property Declaration patterns
  private readonly CSS_BLOCK_PATTERN =
    /(?:^|\s)(?:\.[a-zA-Z0-9_-]+|#[a-zA-Z0-9_-]+|:host|:root|@supports|@media|@container|@layer|@property|@keyframes)[^{]*\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}/gi;

  private readonly CSS_DECLARATION_PATTERN =
    /(?:^|\s)(?:--[\w-]+|[\w-]+)\s*:\s*(?:var\([^)]*\)|#[0-9a-f]{3,8}|rgb[a]?\([^)]*\)|[\w.-]+)(?:\s*;)?/gi;

  /**
   * Cleans inline CSS blocks and UI navigation artifacts from section text.
   *
   * @param text Raw section text
   * @returns Cleaned text
   */
  public cleanSectionText(text: string): string {
    if (!text) return '';
    let cleaned = text
      .replace(this.CSS_BLOCK_PATTERN, ' ')
      .replace(this.CSS_DECLARATION_PATTERN, ' ')
      .replace(/Skip to (main content|content|search|navigation)/gi, ' ')
      .replace(/\s+/g, ' ');

    return cleaned.trim();
  }

  /**
   * Low-information density check.
   * Rejects sections with < 5 words or where non-code text is dominated by UI symbols.
   */
  private isLowInformationText(text: string, type: string): boolean {
    if (type === 'example' || type === 'tutorial' || type === 'api-reference') {
      return false;
    }

    const words = text.split(/\s+/).filter(Boolean);
    if (words.length < 3) return true;

    const letters = (text.match(/[A-Za-z]/g) || []).length;
    const symbols = (text.match(/[{}[\]();:=<>/@#$%^&*]/g) || []).length;

    if (letters === 0) return true;
    if (symbols > letters * 1.5) return true;

    return false;
  }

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

    const rawText = (section.text || '').trim();
    if (!rawText && type !== 'example' && type !== 'tutorial') return false;

    // Structural Breadcrumbs & Link Dumps
    if (this.breadcrumbPattern.test(rawText)) return false;
    if (this.repeatedLinkPattern.test(rawText)) return false;
    if (this.navigationOnlyPattern.test(rawText)) return false;

    // Low information density check
    if (this.isLowInformationText(rawText, type)) return false;

    // Filter out UI noise patterns
    for (const pattern of this.noiseTextPatterns) {
      if (pattern.test(rawText)) return false;
    }

    return true;
  }
}
