import { describe, it, expect } from 'vitest';
import { CpDocumentBuilder } from '../../../src/transformers/cp/formatting/cpDocumentBuilder.js';
import { ExtractedCpProblem } from '../../../src/extractors/cp/types/index.js';

describe('CpTransformer Subsystem', () => {
  const builder = new CpDocumentBuilder();

  it('should format clean training markdown document with Line 1 header, complexity analysis and code', () => {
    const problem: ExtractedCpProblem = {
      id: 'cses-1671',
      source: 'cses',
      title: 'Shortest Routes I',
      category: 'Graph Algorithms',
      url: 'https://cses.fi/problemset/task/1671',
      description: 'There are n cities and m flight connections between them.',
      timeLimit: '1.00 s',
      memoryLimit: '512 MB',
      constraints: ['1 <= n <= 10^5', '1 <= m <= 2*10^5'],
      sampleTests: [{ input: '3 4\n1 2 6\n1 3 2', output: '0 5 2' }],
      solutionEditorial: "Dijkstra's algorithm using min-priority queue.",
      timeComplexity: 'O((V + E) log V)',
      spaceComplexity: 'O(V + E)',
      codeSnippets: [{ language: 'cpp', code: 'int main() { return 0; }' }],
      hints: [],
      tags: ['graph-algorithms', 'cses'],
      charCount: 450,
      wordCount: 75,
      estimatedTokens: 113,
      difficulty: 'hard',
      crawledAt: new Date().toISOString(),
    };

    const doc = builder.build(problem);

    expect(doc.id).toBe('cp-cses-cses-1671');
    expect(doc.source).toBe('cp');
    expect(doc.plugin).toBe('cp');
    expect(doc.text.startsWith('// cp/cses/graph_algorithms/shortest_routes_i.md')).toBe(true);
    expect(doc.text).toContain('# Problem: Shortest Routes I');
    expect(doc.text).toContain('## Category\nGraph Algorithms');
    expect(doc.text).toContain('## Complexity Analysis');
    expect(doc.text).toContain('- **Time Complexity:** O((V + E) log V)');
    expect(doc.text).toContain('```cpp\nint main() { return 0; }\n```');
  });
});
