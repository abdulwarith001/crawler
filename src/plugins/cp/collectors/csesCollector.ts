import axios from 'axios';
import * as cheerio from 'cheerio';
import { RawCpProblem, RawCpProblemSchema } from '../types/index.js';

export class CsesCollector {
  private readonly baseUrl = 'https://cses.fi/problemset';

  /**
   * Fetches and parses all problems from the CSES Problem Set.
   */
  public async collectAll(timeoutMs = 30000): Promise<RawCpProblem[]> {
    const problems: RawCpProblem[] = [];

    try {
      const resp = await axios.get(`${this.baseUrl}/`, {
        timeout: timeoutMs,
        headers: {
          'User-Agent': 'CompetitiveProgrammingIngester/1.0 (Educational Coding Assistant)',
        },
      });

      const $ = cheerio.load(resp.data);
      const categoryBlocks = $('.content > h2');

      const taskLinks: Array<{ id: string; title: string; category: string; url: string }> = [];

      categoryBlocks.each((_, h2) => {
        const category = $(h2).text().trim();
        const ul = $(h2).next('ul.task-list');

        ul.find('li.task a').each((_, a) => {
          const title = $(a).text().trim();
          const href = $(a).attr('href');
          if (href && href.startsWith('/problemset/task/')) {
            const id = href.split('/problemset/task/')[1].replace('/', '');
            taskLinks.push({
              id: `cses-${id}`,
              title,
              category,
              url: `https://cses.fi${href}`,
            });
          }
        });
      });

      // Concurrent fetch of problem details
      const batchSize = 10;
      for (let i = 0; i < taskLinks.length; i += batchSize) {
        const batch = taskLinks.slice(i, i + batchSize);
        const results = await Promise.allSettled(
          batch.map((item) => this.fetchProblem(item.id, item.title, item.category, item.url, timeoutMs))
        );

        for (const res of results) {
          if (res.status === 'fulfilled' && res.value) {
            problems.push(res.value);
          }
        }
      }
    } catch {
      // Graceful fallback if network is unreachable
    }

    return problems;
  }

  private async fetchProblem(
    id: string,
    title: string,
    category: string,
    url: string,
    timeoutMs: number
  ): Promise<RawCpProblem | null> {
    try {
      const resp = await axios.get(url, {
        timeout: timeoutMs,
        headers: {
          'User-Agent': 'CompetitiveProgrammingIngester/1.0 (Educational Coding Assistant)',
        },
      });

      const $ = cheerio.load(resp.data);
      const content = $('.content');

      // Extract time and memory limits
      const detailsText = content.find('ul.task-constraints').text();
      const timeLimitMatch = detailsText.match(/Time limit:\s*([0-9.]+\s*s)/i);
      const memoryLimitMatch = detailsText.match(/Memory limit:\s*([0-9]+\s*MB)/i);

      const timeLimit = timeLimitMatch ? timeLimitMatch[1].trim() : '1.00 s';
      const memoryLimit = memoryLimitMatch ? memoryLimitMatch[1].trim() : '512 MB';

      // Parse problem text sections
      const fullText = content.text();
      const description = content.find('p').first().text().trim() || fullText.slice(0, 500);

      const constraints: string[] = [];
      content.find('h1:contains("Constraints")').nextUntil('h1').find('li').each((_, li) => {
        constraints.push($(li).text().trim());
      });

      const sampleTests: Array<{ input: string; output: string }> = [];
      const codeBlocks = content.find('pre');
      if (codeBlocks.length >= 2) {
        sampleTests.push({
          input: $(codeBlocks[0]).text().trim(),
          output: $(codeBlocks[1]).text().trim(),
        });
      }

      return RawCpProblemSchema.parse({
        id,
        source: 'cses',
        title,
        category,
        url,
        description,
        timeLimit,
        memoryLimit,
        constraints,
        sampleTests,
        hints: [],
        tags: [category.toLowerCase(), 'competitive-programming', 'cses'],
        crawledAt: new Date().toISOString(),
      });
    } catch {
      return null;
    }
  }
}
