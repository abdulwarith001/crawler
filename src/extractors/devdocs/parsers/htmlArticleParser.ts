import * as cheerio from 'cheerio';
import { ExtractedDevDocsArticle, ExtractedDevDocsCodeBlock } from '../types/index.js';

export class HtmlArticleParser {
  /**
   * Parses an HTML article string from DevDocs db.json into a structured ExtractedDevDocsArticle.
   *
   * @param slug Technology slug (e.g. "react")
   * @param articlePath Relative path (e.g. "hooks/useState")
   * @param html Raw HTML partial from db.json
   * @param fallbackTitle Optional title from index.json
   * @param type Optional type from index.json
   * @returns ExtractedDevDocsArticle
   */
  public parse(
    slug: string,
    articlePath: string,
    html: string,
    fallbackTitle?: string,
    type?: string
  ): ExtractedDevDocsArticle {
    const $ = cheerio.load(html || '', null, false);

    // Remove noise elements
    $('script, style, noscript, svg, button, ._attribution, ._links').remove();

    const headings: string[] = [];
    const codeBlocks: ExtractedDevDocsCodeBlock[] = [];
    const tables: string[] = [];
    const callouts: string[] = [];

    // Extract title
    let title = fallbackTitle || '';
    const h1 = $('h1').first().text().trim();
    if (h1) {
      title = h1;
    } else if (!title) {
      const h2 = $('h2').first().text().trim();
      title = h2 || articlePath;
    }

    // Extract headings
    $('h1, h2, h3, h4, h5, h6').each((_, el) => {
      const text = $(el).text().trim();
      if (text) {
        headings.push(text);
      }
    });

    // Extract code blocks
    $('pre').each((_, pre) => {
      const $pre = $(pre);
      const $code = $pre.find('code');
      const codeText = ($code.length > 0 ? $code.text() : $pre.text()).trim();

      if (codeText) {
        let lang = this.detectLanguage($pre, $code, slug);
        codeBlocks.push({ language: lang, code: codeText });

        // Replace pre in DOM with markdown fenced block for text extraction
        $pre.replaceWith(`\n\`\`\`${lang}\n${codeText}\n\`\`\`\n`);
      }
    });

    // Extract tables
    $('table').each((_, table) => {
      const tableMd = this.convertTableToMarkdown($, $(table));
      if (tableMd) {
        tables.push(tableMd);
        $(table).replaceWith(`\n${tableMd}\n`);
      }
    });

    // Extract callouts / notes
    $('blockquote, ._note, ._warning, ._tip, ._callout').each((_, el) => {
      const noteText = $(el).text().trim();
      if (noteText) {
        callouts.push(noteText);
      }
    });

    // Convert headings to markdown in DOM
    $('h1').each((_, el) => { $(el).replaceWith(`\n# ${$(el).text().trim()}\n`); });
    $('h2').each((_, el) => { $(el).replaceWith(`\n## ${$(el).text().trim()}\n`); });
    $('h3').each((_, el) => { $(el).replaceWith(`\n### ${$(el).text().trim()}\n`); });
    $('h4').each((_, el) => { $(el).replaceWith(`\n#### ${$(el).text().trim()}\n`); });
    $('h5').each((_, el) => { $(el).replaceWith(`\n##### ${$(el).text().trim()}\n`); });
    $('h6').each((_, el) => { $(el).replaceWith(`\n###### ${$(el).text().trim()}\n`); });

    // Convert lists
    $('li').each((_, el) => { $(el).replaceWith(`* ${$(el).text().trim()}\n`); });

    // Extract clean markdown body
    let rawText = $.text() || '';
    // Normalize newlines and whitespace
    let markdown = rawText
      .replace(/\r\n/g, '\n')
      .replace(/\n{3,}/g, '\n\n')
      .trim();

    // Ensure title header exists at the top
    if (!markdown.startsWith('#')) {
      markdown = `# ${title}\n\n${markdown}`;
    }

    const tokenEstimate = Math.ceil(markdown.length / 4);

    return {
      slug,
      path: articlePath,
      title,
      type,
      markdown,
      headings,
      codeBlocks,
      tables,
      callouts,
      tokenEstimate,
    };
  }

  private detectLanguage(
    $pre: any,
    $code: any,
    defaultSlug: string
  ): string {
    const classAttr = `${$pre.attr('class') || ''} ${$code.attr('class') || ''}`.toLowerCase();
    const dataLang = $pre.attr('data-language') || $code.attr('data-language');
    if (dataLang) {
      return dataLang.toLowerCase();
    }

    const match = classAttr.match(/(?:language|lang|highlight)[-_]([a-z0-9+#]+)/i);
    if (match && match[1]) {
      return match[1].toLowerCase();
    }

    // Default fallback based on slug
    const cleanSlug = defaultSlug.split('~')[0].toLowerCase();
    if (['react', 'vue', 'angular', 'javascript'].includes(cleanSlug)) return 'javascript';
    if (['typescript'].includes(cleanSlug)) return 'typescript';
    if (['python'].includes(cleanSlug)) return 'python';
    if (['rust'].includes(cleanSlug)) return 'rust';
    if (['go'].includes(cleanSlug)) return 'go';
    if (['css', 'tailwindcss', 'sass', 'less'].includes(cleanSlug)) return 'css';
    if (['html'].includes(cleanSlug)) return 'html';
    if (['bash', 'linux'].includes(cleanSlug)) return 'bash';
    if (['c', 'cpp'].includes(cleanSlug)) return cleanSlug;

    return '';
  }

  private convertTableToMarkdown($: cheerio.CheerioAPI, $table: any): string {
    const rows: string[][] = [];
    $table.find('tr').each((_: number, tr: any) => {
      const cells: string[] = [];
      $(tr)
        .find('th, td')
        .each((_: number, cell: any) => {
          cells.push($(cell).text().trim().replace(/\|/g, '\\|').replace(/\n+/g, ' '));
        });
      if (cells.length > 0) {
        rows.push(cells);
      }
    });

    if (rows.length === 0) return '';

    const colCount = Math.max(...rows.map((r) => r.length));
    const header = rows[0].concat(new Array(colCount - rows[0].length).fill(''));
    const divider = new Array(colCount).fill('---');

    const lines = [
      `| ${header.join(' | ')} |`,
      `| ${divider.join(' | ')} |`,
    ];

    for (let i = 1; i < rows.length; i++) {
      const row = rows[i].concat(new Array(colCount - rows[i].length).fill(''));
      lines.push(`| ${row.join(' | ')} |`);
    }

    return lines.join('\n');
  }
}
