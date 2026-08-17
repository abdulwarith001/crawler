export interface PrioritizedUrl {
  url: string;
  depth: number;
  score: number;
  category?: string;
}

export class CrawlPriorityQueue {
  private items: PrioritizedUrl[] = [];
  private visited = new Set<string>();

  public push(url: string, depth: number, category?: string): void {
    const norm = this.normalizeUrl(url);
    if (this.visited.has(norm)) return;

    const score = this.calculatePriorityScore(url, depth);
    this.items.push({ url, depth, score, category });
    this.items.sort((a, b) => b.score - a.score); // Highest score first
  }

  public pop(): PrioritizedUrl | undefined {
    const item = this.items.shift();
    if (item) {
      this.visited.add(this.normalizeUrl(item.url));
    }
    return item;
  }

  public size(): number {
    return this.items.length;
  }

  public isEmpty(): boolean {
    return this.items.length === 0;
  }

  public isVisited(url: string): boolean {
    return this.visited.has(this.normalizeUrl(url));
  }

  public markVisited(url: string): void {
    this.visited.add(this.normalizeUrl(url));
  }

  private normalizeUrl(url: string): string {
    return url.split('#')[0].replace(/\/+$/, '').toLowerCase();
  }

  private calculatePriorityScore(url: string, depth: number): number {
    const lower = url.toLowerCase();
    let score = 100 - depth * 15; // Deeper pages have slightly lower baseline

    // Highest priority: API endpoints, textbooks, bookshelves, subject catalogs
    if (/bookshelf|category|subject|textbook|course|oer|api/i.test(lower)) {
      score += 80;
    }
    // High priority: pagination, libraries, collections
    if (/page=|offset=|p=\d+|collection|titles|browse/i.test(lower)) {
      score += 40;
    }
    // Low priority: generic author indexes or alphabetical dumps
    if (/browse\/authors|\/authors\/[a-z]#/i.test(lower)) {
      score -= 60;
    }

    return score;
  }
}
