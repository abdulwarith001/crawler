import axios from 'axios';
import type { BookSourceAdapter, DiscoveryConfig, RawBookCandidate } from '../types.js';
import type { DiscoveryCacheManager } from '../cache/discoveryCache.js';

interface OpenStaxBookItem {
  id: number;
  title: string;
  slug: string;
  high_resolution_pdf_url?: string | null;
  low_resolution_pdf_url?: string | null;
  book_share_url?: string | null;
  subject_categories?: Array<{ name: string }>;
}

interface OpenStaxApiResponse {
  items: OpenStaxBookItem[];
}

export class OpenStaxAdapter implements BookSourceAdapter {
  public readonly name = 'OpenStaxAdapter';

  public canHandle(sourceUrl: string): boolean {
    const lower = sourceUrl.toLowerCase();
    return lower.includes('openstax.org');
  }

  public async discover(
    sourceUrl: string,
    config: DiscoveryConfig,
    log: (msg: string) => void = console.log,
    cache?: DiscoveryCacheManager
  ): Promise<RawBookCandidate[]> {
    log(`[OpenStaxAdapter] ⚡ Fast OpenStax textbook catalog discovery from: ${sourceUrl}`);

    const apiUrl = 'https://openstax.org/api/v2/pages/?type=books.Book&fields=title,slug,high_resolution_pdf_url,low_resolution_pdf_url,book_share_url,subject_categories&limit=250';
    const candidates: RawBookCandidate[] = [];

    try {
      const response = await axios.get<OpenStaxApiResponse>(apiUrl, {
        timeout: config.requestTimeoutMs,
        headers: { 'User-Agent': config.userAgent },
      });

      const items = response.data?.items || [];
      log(`[OpenStaxAdapter] Found ${items.length} textbooks in OpenStax master catalog.`);

      for (const item of items) {
        const downloadUrl = item.high_resolution_pdf_url || item.low_resolution_pdf_url;
        if (!downloadUrl) continue;

        const category = item.subject_categories && item.subject_categories.length > 0
          ? item.subject_categories.map((c) => c.name).join(', ')
          : 'College Textbook';

        const candidate: RawBookCandidate = {
          url: downloadUrl,
          sourceUrl: item.book_share_url || sourceUrl,
          sourceDomain: 'openstax.org',
          contextTitle: item.title,
          author: 'OpenStax Authors',
          category,
          formatHint: 'pdf',
          license: 'CC BY 4.0',
        };

        candidates.push(candidate);
        if (cache) {
          await cache.addCandidate(candidate);
        }

        if (candidates.length >= config.maxBooks) break;
      }
    } catch (err: any) {
      log(`[OpenStaxAdapter] ⚠️ OpenStax CMS API unavailable, falling back to curated core textbook seed list.`);

      // Curated direct OpenStax master college textbook list
      const coreBooks: Array<{ title: string; slug: string; category: string }> = [
        { title: 'Calculus Volume 1', slug: 'calculus-volume-1', category: 'Mathematics' },
        { title: 'Calculus Volume 2', slug: 'calculus-volume-2', category: 'Mathematics' },
        { title: 'Calculus Volume 3', slug: 'calculus-volume-3', category: 'Mathematics' },
        { title: 'University Physics Volume 1', slug: 'university-physics-volume-1', category: 'Physics' },
        { title: 'University Physics Volume 2', slug: 'university-physics-volume-2', category: 'Physics' },
        { title: 'University Physics Volume 3', slug: 'university-physics-volume-3', category: 'Physics' },
        { title: 'College Physics 2e', slug: 'college-physics-2e', category: 'Physics' },
        { title: 'Chemistry 2e', slug: 'chemistry-2e', category: 'Chemistry' },
        { title: 'Biology 2e', slug: 'biology-2e', category: 'Biology' },
        { title: 'Principles of Economics 3e', slug: 'principles-economics-3e', category: 'Economics' },
        { title: 'Principles of Microeconomics 3e', slug: 'principles-microeconomics-3e', category: 'Economics' },
        { title: 'Principles of Macroeconomics 3e', slug: 'principles-macroeconomics-3e', category: 'Economics' },
        { title: 'Principles of Management', slug: 'principles-management', category: 'Business' },
        { title: 'Introductory Statistics', slug: 'introductory-statistics', category: 'Mathematics' },
        { title: 'Psychology 2e', slug: 'psychology-2e', category: 'Social Sciences' },
        { title: 'Astronomy 2e', slug: 'astronomy-2e', category: 'Science' },
        { title: 'Anatomy and Physiology 2e', slug: 'anatomy-and-physiology-2e', category: 'Science' },
        { title: 'Microbiology', slug: 'microbiology', category: 'Biology' },
        { title: 'Concepts of Biology', slug: 'concepts-biology', category: 'Biology' },
        { title: 'Organizational Behavior', slug: 'organizational-behavior', category: 'Business' },
      ];

      for (const b of coreBooks) {
        const candidate: RawBookCandidate = {
          url: `https://openstax.org/books/${b.slug}/pages/1-introduction`,
          sourceUrl,
          sourceDomain: 'openstax.org',
          contextTitle: b.title,
          author: 'OpenStax Authors',
          category: b.category,
          formatHint: 'html',
          license: 'CC BY 4.0',
        };
        candidates.push(candidate);
        if (cache) {
          await cache.addCandidate(candidate);
        }
      }
    }

    if (cache) {
      await cache.saveCandidates();
    }

    log(`[OpenStaxAdapter] ✅ Harvested ${candidates.length} OpenStax college textbook(s).`);
    return candidates;
  }
}
