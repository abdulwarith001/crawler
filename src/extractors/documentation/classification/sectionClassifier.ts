import * as cheerio from 'cheerio';
import { DocSection, SectionType } from '../types/index.js';

/**
 * SectionClassifier Subsystem:
 * Evaluates DOM elements in Cheerio and classifies them into 1 of 11 SectionType categories:
 * heading, paragraph, api-reference, example, tutorial, warning, tip, callout, navigation, footer, sidebar.
 */
export class SectionClassifier {
  /**
   * Classifies a Cheerio DOM element into 1 of 11 SectionType categories.
   *
   * @param $ CheerioAPI instance
   * @param el DOM Element
   * @param index Element index
   * @returns DocSection object or null if empty/ignored wrapper
   */
  public classifyElement($: cheerio.CheerioAPI, el: any, index: number): DocSection | null {
    const $el = $(el);
    const tagName = ((el as any).name || (el as any).tagName || '').toLowerCase();
    const classAttr = ($el.attr('class') || '').toLowerCase();
    const idAttr = ($el.attr('id') || '').toLowerCase();
    const roleAttr = ($el.attr('role') || '').toLowerCase();

    const rawHtml = $.html($el);
    const rawText = $el.text().trim();

    if (!rawText && !['img', 'hr', 'br'].includes(tagName)) {
      return null;
    }

    let type: SectionType = 'paragraph';
    let level: number | undefined;
    let title: string | undefined;

    // 1. Navigation
    if (tagName === 'nav' || classAttr.includes('nav') || roleAttr === 'navigation') {
      type = 'navigation';
    }
    // 2. Sidebar
    else if (
      tagName === 'aside' ||
      classAttr.includes('sidebar') ||
      classAttr.includes('toc') ||
      idAttr.includes('toc')
    ) {
      type = 'sidebar';
    }
    // 3. Footer
    else if (tagName === 'footer' || classAttr.includes('footer')) {
      type = 'footer';
    }
    // 4. Heading
    else if (/^h[1-6]$/.test(tagName)) {
      type = 'heading';
      level = parseInt(tagName.replace('h', ''), 10);
      title = rawText;
    }
    // 5. Warning
    else if (
      classAttr.includes('warning') ||
      classAttr.includes('caution') ||
      classAttr.includes('danger') ||
      idAttr.includes('warning')
    ) {
      type = 'warning';
      title = $el.find('h1, h2, h3, h4, h5, h6, strong, .title').first().text().trim() || 'Warning';
    }
    // 6. Tip
    else if (
      classAttr.includes('tip') ||
      classAttr.includes('hint') ||
      classAttr.includes('success') ||
      idAttr.includes('tip')
    ) {
      type = 'tip';
      title = $el.find('h1, h2, h3, h4, h5, h6, strong, .title').first().text().trim() || 'Tip';
    }
    // 7. Callout / Note
    else if (
      classAttr.includes('callout') ||
      classAttr.includes('note') ||
      classAttr.includes('admonition') ||
      classAttr.includes('alert') ||
      idAttr.includes('note')
    ) {
      type = 'callout';
      title = $el.find('h1, h2, h3, h4, h5, h6, strong, .title').first().text().trim() || 'Note';
    }
    // 8. API Reference
    else if (
      classAttr.includes('api') ||
      classAttr.includes('method') ||
      classAttr.includes('signature') ||
      classAttr.includes('endpoint') ||
      idAttr.includes('api')
    ) {
      type = 'api-reference';
      title = $el.find('h1, h2, h3, h4, h5, h6, code').first().text().trim() || 'API Reference';
    }
    // 9. Example
    else if (
      classAttr.includes('example') ||
      classAttr.includes('demo') ||
      idAttr.includes('example')
    ) {
      type = 'example';
      title = 'Example';
    }
    // 10. Tutorial
    else if (
      classAttr.includes('tutorial') ||
      classAttr.includes('guide') ||
      classAttr.includes('step') ||
      idAttr.includes('guide')
    ) {
      type = 'tutorial';
      title = 'Tutorial';
    }

    const sectionId = idAttr || $el.attr('name') || `section-${index + 1}`;

    return {
      id: sectionId,
      type,
      level,
      title,
      html: rawHtml,
      text: rawText,
    };
  }

  /**
   * Iterates DOM sections and classifies them into SectionType objects.
   *
   * @param $ CheerioAPI instance
   * @returns Array of DocSection objects
   */
  public extractSections($: cheerio.CheerioAPI): DocSection[] {
    const sections: DocSection[] = [];
    const rootContainer = $('main, article, .content, .documentation, body').first();
    const children = rootContainer.children();

    // If root container only contains a single section/article wrapper, step inside it
    let targetElements = children;
    if (children.length === 1 && ['article', 'div', 'main', 'section'].includes(((children[0] as any).name || '').toLowerCase())) {
      targetElements = $(children[0]).children();
    }

    targetElements.each((idx, el) => {
      const section = this.classifyElement($, el, idx);
      if (section) {
        sections.push(section);
      }
    });

    return sections;
  }
}
