import axios from 'axios';
import * as cheerio from 'cheerio';
import { RawCpProblem, RawCpProblemSchema } from '../types/index.js';

export class CpAlgorithmsCollector {
  private readonly baseUrl = 'https://cp-algorithms.com';

  /**
   * Fetches algorithmic tutorials and reference implementations from cp-algorithms.com.
   */
  public async collectAll(timeoutMs = 30000): Promise<RawCpProblem[]> {
    const algorithms: RawCpProblem[] = [];

    // Core algorithm topics in competitive programming
    const coreTopics = [
      { slug: 'graph/dijkstra.html', title: "Dijkstra's Algorithm", category: 'Graph Algorithms', tags: ['dijkstra', 'shortest-path', 'graph'] },
      { slug: 'graph/bellman_ford.html', title: 'Bellman-Ford Algorithm', category: 'Graph Algorithms', tags: ['bellman-ford', 'negative-cycle', 'graph'] },
      { slug: 'graph/floyd_warshall_algorithm.html', title: 'Floyd-Warshall Algorithm', category: 'Graph Algorithms', tags: ['all-pairs-shortest-path', 'floyd-warshall'] },
      { slug: 'graph/01_bfs.html', title: '0-1 BFS', category: 'Graph Algorithms', tags: ['bfs', 'shortest-path'] },
      { slug: 'graph/bridge-searching.html', title: 'Finding Bridges in O(N+M)', category: 'Graph Algorithms', tags: ['tarjan', 'bridges', 'dfs'] },
      { slug: 'graph/cutpoints.html', title: 'Finding Articulation Points', category: 'Graph Algorithms', tags: ['articulation-points', 'dfs'] },
      { slug: 'graph/strongly-connected-components.html', title: 'Strongly Connected Components (Tarjan & Kosaraju)', category: 'Graph Algorithms', tags: ['scc', 'tarjan', 'kosaraju'] },
      { slug: 'graph/topological-sort.html', title: 'Topological Sorting', category: 'Graph Algorithms', tags: ['dag', 'topological-sort'] },
      { slug: 'data_structures/segment_tree.html', title: 'Segment Tree', category: 'Range Queries', tags: ['segment-tree', 'range-queries'] },
      { slug: 'data_structures/fenwick.html', title: 'Fenwick Tree (Binary Indexed Tree)', category: 'Range Queries', tags: ['fenwick-tree', 'bit', 'range-queries'] },
      { slug: 'data_structures/disjoint_set_union.html', title: 'Disjoint Set Union (DSU / Union-Find)', category: 'Data Structures', tags: ['dsu', 'union-find'] },
      { slug: 'data_structures/sparse-table.html', title: 'Sparse Table (Range Minimum Query)', category: 'Range Queries', tags: ['sparse-table', 'rmq'] },
      { slug: 'data_structures/treap.html', title: 'Treap (Cartesian Tree)', category: 'Tree Algorithms', tags: ['treap', 'balanced-bst'] },
      { slug: 'algebra/binary-exp.html', title: 'Binary Exponentiation', category: 'Mathematics', tags: ['modular-arithmetic', 'fast-pow'] },
      { slug: 'algebra/euclid-algorithm.html', title: 'Euclidean Algorithm for GCD', category: 'Mathematics', tags: ['gcd', 'extended-euclid'] },
      { slug: 'algebra/prime-sieve-linear.html', title: 'Linear Sieve for Primes', category: 'Mathematics', tags: ['prime-sieve', 'euler-sieve'] },
      { slug: 'algebra/fft.html', title: 'Fast Fourier Transform (FFT)', category: 'Mathematics', tags: ['fft', 'polynomial-multiplication'] },
      { slug: 'string/prefix-function.html', title: 'Prefix Function - Knuth-Morris-Pratt (KMP)', category: 'String Algorithms', tags: ['kmp', 'string-matching'] },
      { slug: 'string/z-function.html', title: 'Z-Function Algorithm', category: 'String Algorithms', tags: ['z-algorithm', 'string-matching'] },
      { slug: 'string/suffix-automaton.html', title: 'Suffix Automaton', category: 'String Algorithms', tags: ['suffix-automaton', 'strings'] },
      { slug: 'dynamic_programming/knapsack.html', title: '0-1 and Unbounded Knapsack DP', category: 'Dynamic Programming', tags: ['knapsack', 'dynamic-programming'] },
      { slug: 'dynamic_programming/divide-and-conquer-dp.html', title: 'Divide and Conquer Optimization', category: 'Dynamic Programming', tags: ['dp-optimization', 'divide-and-conquer'] },
      { slug: 'geometry/convex-hull.html', title: "Convex Hull (Graham's Scan & Monotone Chain)", category: 'Geometry', tags: ['convex-hull', 'computational-geometry'] },
    ];

    for (const topic of coreTopics) {
      try {
        const url = `${this.baseUrl}/${topic.slug}`;
        const resp = await axios.get(url, {
          timeout: timeoutMs,
          headers: {
            'User-Agent': 'CompetitiveProgrammingIngester/1.0 (Educational Coding Assistant)',
          },
        });

        const $ = cheerio.load(resp.data);
        $('script, style, nav, footer, .sidebar').remove();

        const mainContent = $('main, #content, body');
        const text = mainContent.text().trim();
        const firstParagraph = mainContent.find('p').first().text().trim() || text.slice(0, 400);

        const codeSnippets: Array<{ language: string; code: string }> = [];
        mainContent.find('pre code, pre').each((_, codeEl) => {
          const codeText = $(codeEl).text().trim();
          if (codeText.length > 20) {
            codeSnippets.push({
              language: 'cpp',
              code: codeText,
            });
          }
        });

        algorithms.push(
          RawCpProblemSchema.parse({
            id: `cp-algo-${topic.slug.replace(/[\/.]/g, '-').replace('-html', '')}`,
            source: 'cp-algorithms',
            title: topic.title,
            category: topic.category,
            url,
            description: firstParagraph,
            solutionEditorial: text,
            timeComplexity: 'O(N log N) / O(V + E)',
            spaceComplexity: 'O(N) / O(V + E)',
            codeSnippets,
            tags: topic.tags,
            crawledAt: new Date().toISOString(),
          })
        );
      } catch {
        // Fallback gracefully on individual page fetch failure
      }
    }

    return algorithms;
  }
}
