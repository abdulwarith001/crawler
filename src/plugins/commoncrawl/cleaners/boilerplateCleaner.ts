export class BoilerplateCleaner {
  private static readonly BOILERPLATE_PATTERNS = [
    /^(we use cookies|this website uses cookies|by using this website, you agree|accept all cookies|cookie policy|cookie settings|manage cookies)[\s\S]*?$/im,
    /^all rights reserved\.?$/im,
    /^copyright\s*©?\s*\d{4}[\s\S]*?$/im,
    /^terms of service|privacy policy|contact us|about us|sitemap$/im,
    /^share on (facebook|twitter|linkedin|reddit|whatsapp|pinterest)$/im,
    /^subscribe to our newsletter|sign up for our newsletter|enter your email/im,
    /^skip to (content|main content|navigation)$/im,
    /^enable javascript to view this website properly/im,
  ];

  /**
   * Cleans common web boilerplate lines (cookie walls, newsletter popups, copyright footers).
   */
  public static clean(text: string): { cleanedText: string; boilerplateLinesRemoved: number } {
    const rawLines = text.split('\n');
    let removedCount = 0;
    const cleanLines: string[] = [];

    for (const line of rawLines) {
      const trimmed = line.trim();
      if (!trimmed) {
        cleanLines.push('');
        continue;
      }

      // Check if line matches common boilerplate
      const isBoilerplate = this.BOILERPLATE_PATTERNS.some((pattern) => pattern.test(trimmed));
      if (isBoilerplate && trimmed.length < 300) {
        removedCount++;
        continue;
      }

      cleanLines.push(trimmed);
    }

    const cleanedText = cleanLines.join('\n').replace(/\n{3,}/g, '\n\n').trim();
    return { cleanedText, boilerplateLinesRemoved: removedCount };
  }
}
