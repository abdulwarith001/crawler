import * as cheerio from 'cheerio';
import { StackCodeBlock } from '../types/index.js';

/**
 * CodeExtractor Subsystem:
 * Parses HTML body content from Stack Overflow questions and answers,
 * extracting <pre><code> code blocks and inline <code> snippets while preserving raw markup.
 */
export class CodeExtractor {
  /**
   * Extracts code blocks and inline code snippets from HTML body string.
   *
   * @param htmlContent HTML body content string
   * @returns Array of StackCodeBlock objects
   */
  public extractCodeBlocks(htmlContent: string): StackCodeBlock[] {
    if (!htmlContent) return [];

    const $ = cheerio.load(htmlContent);
    const blocks: StackCodeBlock[] = [];

    // 1. Extract <pre><code> blocks
    $('pre').each((_, el) => {
      const pre = $(el);
      const codeChild = pre.find('code');
      const target = codeChild.length > 0 ? codeChild : pre;

      const rawCode = target.text();
      const rawHtml = $.html(pre);

      let language = 'text';
      const classAttr = (pre.attr('class') || '') + ' ' + (target.attr('class') || '');
      const langMatch = classAttr.match(/(?:language|lang|highlight)[-_\s]([a-zA-Z0-9_+-]+)/i);

      if (langMatch && langMatch[1]) {
        language = langMatch[1].toLowerCase();
      } else if (classAttr.includes('js') || classAttr.includes('javascript')) {
        language = 'javascript';
      } else if (classAttr.includes('ts') || classAttr.includes('typescript')) {
        language = 'typescript';
      } else if (classAttr.includes('py') || classAttr.includes('python')) {
        language = 'python';
      }

      blocks.push({
        language,
        code: rawCode,
        html: rawHtml,
        isInline: false,
      });

      // Remove from DOM to avoid duplicate inline extraction
      pre.remove();
    });

    // 2. Extract standalone inline <code> elements
    $('code').each((_, el) => {
      const codeEl = $(el);
      const rawCode = codeEl.text().trim();
      const rawHtml = $.html(codeEl);

      if (!rawCode) return;

      blocks.push({
        language: 'text',
        code: rawCode,
        html: rawHtml,
        isInline: true,
      });
    });

    return blocks;
  }
}
