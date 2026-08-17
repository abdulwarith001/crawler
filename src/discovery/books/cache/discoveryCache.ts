import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import type { DiscoveredBook, RawBookCandidate } from '../types.js';

export class DiscoveryCacheManager {
  private cacheDir: string;
  private visitedFile: string;
  private candidatesFile: string;
  private validatedFile: string;

  private visitedSet = new Set<string>();
  private candidatesMap = new Map<string, RawBookCandidate>();
  private validatedMap = new Map<string, DiscoveredBook>();
  private isInitialized = false;

  constructor(cacheDir: string = '.cache/discovered') {
    this.cacheDir = cacheDir;
    this.visitedFile = path.join(cacheDir, 'visited_pages.json');
    this.candidatesFile = path.join(cacheDir, 'candidates.json');
    this.validatedFile = path.join(cacheDir, 'validated_books.json');
  }

  /**
   * Initializes cache by reading existing state from .cache/discovered
   */
  async init(): Promise<{ visitedCount: number; candidateCount: number; validatedCount: number }> {
    if (this.isInitialized) {
      return {
        visitedCount: this.visitedSet.size,
        candidateCount: this.candidatesMap.size,
        validatedCount: this.validatedMap.size,
      };
    }

    await fs.mkdir(this.cacheDir, { recursive: true });

    // 1. Load Visited Pages
    try {
      const raw = await fs.readFile(this.visitedFile, 'utf-8');
      const list: string[] = JSON.parse(raw);
      list.forEach((url) => this.visitedSet.add(url));
    } catch {
      // file may not exist yet
    }

    // 2. Load Discovered Candidates
    try {
      const raw = await fs.readFile(this.candidatesFile, 'utf-8');
      const list: RawBookCandidate[] = JSON.parse(raw);
      list.forEach((cand) => this.candidatesMap.set(cand.url, cand));
    } catch {
      // file may not exist yet
    }

    // 3. Load Validated Books
    try {
      const raw = await fs.readFile(this.validatedFile, 'utf-8');
      const list: DiscoveredBook[] = JSON.parse(raw);
      list.forEach((b) => this.validatedMap.set(b.url, b));
    } catch {
      // file may not exist yet
    }

    this.isInitialized = true;

    return {
      visitedCount: this.visitedSet.size,
      candidateCount: this.candidatesMap.size,
      validatedCount: this.validatedMap.size,
    };
  }

  isPageVisited(url: string): boolean {
    return this.visitedSet.has(url);
  }

  async recordVisitedPage(url: string): Promise<void> {
    if (!this.visitedSet.has(url)) {
      this.visitedSet.add(url);
    }
  }

  async saveVisitedPages(): Promise<void> {
    await fs.mkdir(this.cacheDir, { recursive: true });
    await fs.writeFile(this.visitedFile, JSON.stringify(Array.from(this.visitedSet), null, 2), 'utf-8');
  }

  getCandidates(): RawBookCandidate[] {
    return Array.from(this.candidatesMap.values());
  }

  async addCandidate(candidate: RawBookCandidate): Promise<void> {
    this.candidatesMap.set(candidate.url, candidate);
  }

  async saveCandidates(): Promise<void> {
    await fs.mkdir(this.cacheDir, { recursive: true });
    await fs.writeFile(
      this.candidatesFile,
      JSON.stringify(Array.from(this.candidatesMap.values()), null, 2),
      'utf-8'
    );
  }

  getValidatedBooks(): DiscoveredBook[] {
    return Array.from(this.validatedMap.values());
  }

  async addValidatedBook(book: DiscoveredBook): Promise<void> {
    this.validatedMap.set(book.url, book);
  }

  async saveValidatedBooks(): Promise<void> {
    await fs.mkdir(this.cacheDir, { recursive: true });
    await fs.writeFile(
      this.validatedFile,
      JSON.stringify(Array.from(this.validatedMap.values()), null, 2),
      'utf-8'
    );
  }

  async clear(): Promise<void> {
    this.visitedSet.clear();
    this.candidatesMap.clear();
    this.validatedMap.clear();
    await fs.rm(this.cacheDir, { recursive: true, force: true }).catch(() => {});
  }
}
