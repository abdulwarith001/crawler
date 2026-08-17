/**
 * Illustration & Caption Preservation Handler.
 *
 * Distinguishes standalone extraction placeholders (e.g. a bare "[Illustration]" with no text)
 * from meaningful illustration captions (e.g. "[Illustration: Portrait of Alice by John Tenniel]").
 * Preserves captions, descriptions, figure labels, and surrounding textual information verbatim.
 */
export class IllustrationHandler {
  /**
   * Cleans only standalone empty placeholders while strictly preserving meaningful captions.
   */
  static processTextMarkers(text: string): string {
    return text
      // Replace standalone empty placeholders that have no caption/colon/description
      // Matches [Illustration] or [Image] on its own without colon or caption following
      .replace(/^[ \t]*\[(?:Illustration|Image|Figure|Picture)\][ \t]*$/gim, '')
      // Preserve all captioned markers like [Illustration: Caption], [Figure 1.2: Diagram] verbatim
      .replace(/\n{3,}/g, '\n\n')
      .trim();
  }

  /**
   * Extracts meaningful caption text from an HTML/EPUB element (figure, img, figcaption).
   */
  static extractElementCaption($el: any, $: any): string | null {
    // If it's a figure or figcaption, get text
    const figcaptionText = $el.find('figcaption').text().trim() || ($el.is('figcaption') ? $el.text().trim() : '');
    if (figcaptionText) {
      return `[Illustration: ${figcaptionText}]`;
    }

    // If it's an img tag, check alt / title attributes
    const alt = $el.attr('alt')?.trim();
    const title = $el.attr('title')?.trim();
    const caption = alt || title;

    if (caption && caption.length > 0) {
      // Filter out generic boilerplate alt texts like "image", "spacer", "bullet"
      const lower = caption.toLowerCase();
      if (!['image', 'img', 'photo', 'picture', 'spacer', 'icon', 'bullet'].includes(lower)) {
        return `[Illustration: ${caption}]`;
      }
    }

    return null;
  }
}
