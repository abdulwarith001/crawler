import * as cheerio from 'cheerio';
import { BlockType, WikiSection, WikiSummary } from '../types/index.js';

/**
 * BlockClassifier Subsystem:
 * Inspects DOM elements in Wikipedia articles and classifies each block into 1 of 10 BlockType categories:
 * summary, heading, paragraph, table, infobox, reference, category, image, navigation, footer.
 */
export class BlockClassifier {
  /**
   * Classifies Cheerio element into 1 of 10 BlockType categories.
   */
  public classifyElement($el: cheerio.Cheerio<any>, isBeforeFirstHeading: boolean): BlockType {
    const rawTag = ($el.get(0) as any)?.name || ($el.get(0) as any)?.tagName || '';
    const tagName = String(rawTag).toLowerCase();

    const className = ($el.attr('class') || '').toLowerCase();
    const id = ($el.attr('id') || '').toLowerCase();

    if (id === 'mw-normal-catlinks' || className.includes('catlinks')) {
      return 'category';
    }
    if (className.includes('reflist') || className.includes('references') || id.includes('cite_note')) {
      return 'reference';
    }
    if (className.includes('infobox')) {
      return 'infobox';
    }
    if (className.includes('navbox') || className.includes('vertical-navbox')) {
      return 'navigation';
    }
    if (id.includes('footer') || className.includes('mw-footer')) {
      return 'footer';
    }
    if (className.includes('thumb') || tagName === 'figure' || className.includes('image')) {
      return 'image';
    }
    if (/^h[1-6]$/.test(tagName)) {
      return 'heading';
    }
    if (tagName === 'table') {
      return 'table';
    }
    if (tagName === 'p') {
      return isBeforeFirstHeading ? 'summary' : 'paragraph';
    }

    return 'paragraph';
  }

  /**
   * Parses article HTML, extracts sections and lead summary.
   */
  public extractSectionsAndSummary(htmlContent: string): {
    summary: WikiSummary;
    sections: WikiSection[];
  } {
    if (!htmlContent) {
      return {
        summary: { text: '', html: '' },
        sections: [],
      };
    }

    const $ = cheerio.load(htmlContent);
    const parserOutput = $('#mw-content-text .mw-parser-output, .mw-parser-output');
    let mainContainer = parserOutput.length > 0 ? parserOutput.first() : $('#mw-content-text, body').first();

    // Unwrap single container wrapper if necessary
    const firstChild = mainContainer.children().first();
    const firstChildTag = (firstChild.prop('tagName') || (firstChild.get(0) as any)?.name || '').toLowerCase();

    if (
      mainContainer.children().length === 1 &&
      ['div', 'main', 'article', 'section', 'body'].includes(firstChildTag)
    ) {
      mainContainer = firstChild;
    }

    const sections: WikiSection[] = [];
    const summaryTexts: string[] = [];
    const summaryHtmls: string[] = [];

    let isBeforeFirstHeading = true;
    let sectionCount = 0;

    mainContainer.children().each((_, child) => {
      const $el = $(child);
      const rawTag = (child as any).name || (child as any).tagName || '';
      const tagName = String(rawTag).toLowerCase();

      if (/^h[1-6]$/.test(tagName)) {
        isBeforeFirstHeading = false;
      }

      const blockType = this.classifyElement($el, isBeforeFirstHeading);
      const text = $el.text().trim();
      const rawHtml = $.html($el);

      if (!text && blockType === 'paragraph') return;

      sectionCount++;
      const sectionId = $el.attr('id') || `section-${sectionCount}`;

      let headingLevel: number | undefined;
      let title: string | undefined;

      if (blockType === 'heading') {
        headingLevel = parseInt(tagName.replace('h', ''), 10);
        title = text;
      }

      const section: WikiSection = {
        id: sectionId,
        type: blockType,
        title,
        level: headingLevel,
        html: rawHtml,
        text,
      };

      sections.push(section);

      if (blockType === 'summary') {
        summaryTexts.push(text);
        summaryHtmls.push(rawHtml);
      }
    });

    return {
      summary: {
        text: summaryTexts.join('\n\n'),
        html: summaryHtmls.join(''),
      },
      sections,
    };
  }
}
