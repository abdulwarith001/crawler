export class StemCategoryFilter {
  private readonly stemKeywords: string[];

  constructor(customKeywords?: string[]) {
    this.stemKeywords = (customKeywords && customKeywords.length > 0
      ? customKeywords
      : [
          'computer',
          'software',
          'programming',
          'algorithm',
          'data structure',
          'mathematics',
          'algebra',
          'calculus',
          'geometry',
          'physics',
          'quantum',
          'cryptograph',
          'network',
          'operating system',
          'artificial intelligence',
          'machine learning',
          'deep learning',
          'database',
          'distributed',
          'cloud computing',
          'compiler',
          'electronics',
          'information theory',
          'logic',
          'robotics',
          'signal processing',
          'hardware',
          'semiconductor',
          'microprocessor',
          'telecommunication',
          'automation',
          'cybersecurity',
          'statistical',
        ]
    ).map((k) => k.toLowerCase());
  }

  /**
   * Evaluates whether an article qualifies as a technical / STEM topic.
   */
  public isStemArticle(title: string, categories: string[], wikitextSample: string): boolean {
    const combined = `${title} ${categories.join(' ')} ${wikitextSample.slice(0, 1000)}`.toLowerCase();

    for (const keyword of this.stemKeywords) {
      if (combined.includes(keyword)) {
        return true;
      }
    }

    return false;
  }
}
