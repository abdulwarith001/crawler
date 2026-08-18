import axios from 'axios';
import * as cheerio from 'cheerio';
import { RawCpProblem, RawCpProblemSchema } from '../types/index.js';

export class ProjectEulerCollector {
  private readonly baseUrl = 'https://projecteuler.net';

  /**
   * Collects algorithmic and mathematical problem statements from Project Euler.
   *
   * @param maxProblems Number of problems to harvest (default: 100)
   * @param timeoutMs Request timeout in ms
   */
  public async collectAll(maxProblems = 100, timeoutMs = 30000): Promise<RawCpProblem[]> {
    const problems: RawCpProblem[] = [];

    // Collect problems 1 through maxProblems
    const ids: number[] = Array.from({ length: maxProblems }, (_, i) => i + 1);

    const batchSize = 10;
    for (let i = 0; i < ids.length; i += batchSize) {
      const batch = ids.slice(i, i + batchSize);
      const results = await Promise.allSettled(
        batch.map((id) => this.fetchProblem(id, timeoutMs))
      );

      for (const res of results) {
        if (res.status === 'fulfilled' && res.value) {
          problems.push(res.value);
        }
      }
    }

    return problems;
  }

  private async fetchProblem(id: number, timeoutMs: number): Promise<RawCpProblem | null> {
    try {
      const url = `${this.baseUrl}/problem=${id}`;
      const resp = await axios.get(url, {
        timeout: timeoutMs,
        headers: {
          'User-Agent': 'CompetitiveProgrammingIngester/1.0 (Educational Coding Assistant)',
        },
      });

      const $ = cheerio.load(resp.data);
      const title = $('h2').first().text().trim() || `Problem ${id}`;
      const problemContent = $('.problem_content');
      const description = problemContent.text().trim();

      if (!description || description.length < 30) return null;

      return RawCpProblemSchema.parse({
        id: `euler-${id}`,
        source: 'project-euler',
        title: `Project Euler ${id}: ${title}`,
        category: 'Mathematics & Number Theory',
        url,
        description,
        tags: ['project-euler', 'mathematics', 'number-theory', 'algorithms'],
        crawledAt: new Date().toISOString(),
      });
    } catch {
      return null;
    }
  }
}
