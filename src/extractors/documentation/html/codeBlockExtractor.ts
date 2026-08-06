import * as cheerio from 'cheerio';
import { DocCodeBlock } from '../types/index.js';

/**
 * CodeBlockExtractor Subsystem:
 * Extracts code block elements (<pre><code>) from Cheerio DOM objects,
 * identifying language attributes while strictly preserving raw text and HTML.
 */
export class CodeBlockExtractor {
  /**
   * Extracts code blocks from Cheerio DOM instance.
   *
   * @param $ CheerioAPI instance
   * @returns Array of DocCodeBlock objects
   */
  public extractCodeBlocks($: cheerio.CheerioAPI): DocCodeBlock[] {
    const blocks: DocCodeBlock[] = [];

    $('pre').each((_, el) => {
      const pre = $(el);
      const codeChild = pre.find('code');
      const target = codeChild.length > 0 ? codeChild : pre;

      const rawCode = target.text();
      const rawHtml = $.html(pre);

      let language = 'text';

      // Inspect class names for language hints (e.g. language-typescript, lang-js, highlight-python)
      const classAttr = (pre.attr('class') || '') + ' ' + (target.attr('class') || '');
      const langMatch = classAttr.match(/(?:language|lang|highlight)[-_\s]([a-zA-Z0-9_+-]+)/i);

      if (langMatch && langMatch[1]) {
        language = langMatch[1].toLowerCase();
      } else if (classAttr.includes('bash') || classAttr.includes('shell')) {
        language = 'bash';
      } else if (classAttr.includes('json')) {
        language = 'json';
      } else if (classAttr.includes('typescript') || classAttr.includes('ts')) {
        language = 'typescript';
      } else if (classAttr.includes('javascript') || classAttr.includes('js')) {
        language = 'javascript';
      }

      blocks.push({
        language,
        code: rawCode,
        html: rawHtml,
      });
    });

    return blocks;
  }
}
