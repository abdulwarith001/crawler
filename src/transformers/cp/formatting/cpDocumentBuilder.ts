import { ExtractedCpProblem } from '../../../extractors/cp/types/index.js';
import { TransformedCpDocument, TransformedCpDocumentSchema } from '../types/index.js';

export class CpDocumentBuilder {
  /**
   * Builds a structured pre-training markdown document from an extracted CP problem.
   */
  public build(problem: ExtractedCpProblem): TransformedCpDocument {
    const slugSource = problem.source.toLowerCase().replace(/[^a-z0-9]/g, '_');
    const slugCategory = problem.category.toLowerCase().replace(/[^a-z0-9]/g, '_');
    const slugTitle = problem.title.toLowerCase().replace(/[^a-z0-9]/g, '_');

    const header = `// cp/${slugSource}/${slugCategory}/${slugTitle}.md`;

    const sections: string[] = [header, `# Problem: ${problem.title}\n`];

    sections.push(`## Category\n${problem.category}\n`);
    sections.push(`## Difficulty\n${problem.difficulty.toUpperCase()}\n`);

    sections.push(`## Problem Description\n${problem.description.trim()}\n`);

    if (problem.inputSpecification) {
      sections.push(`## Input Specification\n${problem.inputSpecification.trim()}\n`);
    }

    if (problem.outputSpecification) {
      sections.push(`## Output Specification\n${problem.outputSpecification.trim()}\n`);
    }

    if (problem.constraints && problem.constraints.length > 0) {
      sections.push(`## Constraints\n${problem.constraints.map((c: string) => `- ${c}`).join('\n')}\n`);
    }

    if (problem.sampleTests && problem.sampleTests.length > 0) {
      sections.push(`## Examples`);
      problem.sampleTests.forEach((test: { input: string; output: string; explanation?: string }, idx: number) => {
        sections.push(`### Example ${idx + 1}`);
        sections.push(`#### Input\n\`\`\`text\n${test.input.trim()}\n\`\`\``);
        sections.push(`#### Output\n\`\`\`text\n${test.output.trim()}\n\`\`\``);
        if (test.explanation) {
          sections.push(`#### Explanation\n${test.explanation.trim()}`);
        }
      });
      sections.push('');
    }

    if (problem.solutionEditorial && problem.solutionEditorial.trim().length > 0) {
      sections.push(`## Algorithmic Solution & Theory\n${problem.solutionEditorial.trim()}\n`);
    }

    if (problem.timeComplexity || problem.spaceComplexity) {
      sections.push(`## Complexity Analysis`);
      if (problem.timeComplexity) sections.push(`- **Time Complexity:** ${problem.timeComplexity}`);
      if (problem.spaceComplexity) sections.push(`- **Space Complexity:** ${problem.spaceComplexity}`);
      sections.push('');
    }

    if (problem.codeSnippets && problem.codeSnippets.length > 0) {
      const editorialTrimmed = problem.solutionEditorial?.trim() || '';
      // Filter out code snippets that duplicate the editorial or are just raw markdown text already rendered
      const validCodeSnippets = problem.codeSnippets.filter((snippet) => {
        const snippetTrimmed = snippet.code.trim();
        if (!snippetTrimmed) return false;
        if (snippetTrimmed === editorialTrimmed) return false;
        if (editorialTrimmed.length > 50 && editorialTrimmed.includes(snippetTrimmed)) return false;
        return true;
      });

      if (validCodeSnippets.length > 0) {
        sections.push(`## Reference Implementation`);
        for (const snippet of validCodeSnippets) {
          const lang = snippet.language.toLowerCase().replace('c++', 'cpp').replace('py', 'python');
          sections.push(`\`\`\`${lang}\n${snippet.code.trim()}\n\`\`\``);
        }
        sections.push('');
      }
    }

    const fullMarkdown = sections.join('\n').trim();
    const charCount = fullMarkdown.length;
    const wordCount = fullMarkdown.split(/\s+/).filter(Boolean).length;
    const estimatedTokens = Math.ceil(charCount / 4);

    return TransformedCpDocumentSchema.parse({
      id: `cp-${slugSource}-${problem.id}`,
      source: 'cp',
      plugin: 'cp',
      title: problem.title,
      category: problem.category,
      difficulty: problem.difficulty,
      url: problem.url,
      text: fullMarkdown,
      metadata: {
        sourceSystem: problem.source,
        tags: problem.tags,
        charCount,
        wordCount,
        estimatedTokens,
        timeLimit: problem.timeLimit,
        memoryLimit: problem.memoryLimit,
        transformedAt: new Date().toISOString(),
      },
    });
  }
}
