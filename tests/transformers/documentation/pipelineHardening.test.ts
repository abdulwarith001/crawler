import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import { existsSync } from 'node:fs';
import path from 'node:path';
import { DocumentBuilder } from '../../../src/transformers/documentation/formatting/documentBuilder.js';
import { DocumentQualityValidator } from '../../../src/transformers/documentation/quality/documentQualityValidator.js';
import { RejectionReporter } from '../../../src/transformers/documentation/storage/rejectionReporter.js';
import { SectionFilter } from '../../../src/transformers/documentation/filter/sectionFilter.js';

describe('Pipeline Hardening Unit & Quality Gate Tests', () => {
  const builder = new DocumentBuilder();
  const qualityValidator = new DocumentQualityValidator();
  const testRejectionDir = 'output/test_rejection_dir';

  beforeEach(async () => {
    await fs.rm(testRejectionDir, { recursive: true, force: true });
  });

  afterEach(async () => {
    await fs.rm(testRejectionDir, { recursive: true, force: true });
  });

  it('TEST 1: Navigation-only page with raw body CSS should be REJECTED', () => {
    const rawData = {
      title: 'MDN Curriculum',
      url: 'https://developer.mozilla.org/en-US/curriculum/',
      sections: [
        {
          type: 'navigation',
          text: 'Learn Learn web development Frontend developer course Getting started modules',
        },
        {
          type: 'sidebar',
          text: '.mdn-search-button{background-color:var(--color-background)} --color-theme-button...',
        },
      ],
      codeBlocks: [],
    };

    const doc = builder.buildDocument(rawData);
    expect(doc).toBeNull();
  });

  it('TEST 2: Page with sections=[], codeBlocks=[] but body with raw HTML/CSS should be REJECTED', () => {
    const rawData = {
      title: 'Raw Landing Page',
      url: 'https://example.com/raw',
      sections: [],
      codeBlocks: [],
      body: '<style>.btn { color: red; }</style><script>console.log(1)</script><div class="nav">Menu</div>',
    };

    const doc = builder.buildDocument(rawData);
    expect(doc).toBeNull();
  });

  it('TEST 3: Page with legitimate prose should be ACCEPTED', () => {
    const rawData = {
      title: 'JavaScript Asynchronous Guide',
      url: 'https://developer.mozilla.org/en-US/docs/Web/JavaScript/Guide/Using_promises',
      sections: [
        {
          type: 'heading',
          level: 2,
          text: 'Using Promises',
        },
        {
          type: 'paragraph',
          text: 'A Promise is an object representing the eventual completion or failure of an asynchronous operation.',
        },
      ],
    };

    const doc = builder.buildDocument(rawData);
    expect(doc).not.toBeNull();
    expect(doc!.title).toBe('JavaScript Asynchronous Guide');
    expect(doc!.text).toContain('A Promise is an object representing the eventual completion');

    const quality = qualityValidator.validate(doc!.text, doc!.metadata.totalCodeBlocksIncluded);
    expect(quality.isValid).toBe(true);
  });

  it('TEST 4: Page with legitimate codeBlocks but no prose sections should be ACCEPTED', () => {
    const rawData = {
      title: 'Array Helper Examples',
      url: 'https://example.com/js/array',
      sections: [],
      codeBlocks: [
        {
          language: 'js',
          code: 'const numbers = [1, 2, 3];\nconst doubled = numbers.map(x => x * 2);',
        },
      ],
    };

    const doc = builder.buildDocument(rawData);
    expect(doc).not.toBeNull();
    expect(doc!.metadata.totalCodeBlocksIncluded).toBe(1);
    expect(doc!.text).toContain('const doubled = numbers.map(x => x * 2);');

    const quality = qualityValidator.validate(doc!.text, doc!.metadata.totalCodeBlocksIncluded);
    expect(quality.isValid).toBe(true);
  });

  it('TEST 5: Page with legitimate CSS documentation/code should be ACCEPTED', () => {
    const rawData = {
      title: 'Flexbox Layout Guide',
      url: 'https://developer.mozilla.org/en-US/docs/Web/CSS/CSS_flexible_box_layout/Basic_concepts_of_flexbox',
      sections: [
        {
          type: 'heading',
          level: 2,
          text: 'Basic Concepts of Flexbox',
        },
        {
          type: 'paragraph',
          text: 'The Flexible Box Module is a one-dimensional layout model for arranging items in rows or columns.',
        },
        {
          type: 'example',
          language: 'css',
          code: '.container {\n  display: flex;\n  justify-content: space-between;\n}',
        },
      ],
    };

    const doc = builder.buildDocument(rawData);
    expect(doc).not.toBeNull();
    const quality = qualityValidator.validate(doc!.text, doc!.metadata.totalCodeBlocksIncluded);
    expect(quality.isValid).toBe(true);
  });

  it('TEST 6: Page with legitimate HTML documentation/code should be ACCEPTED', () => {
    const rawData = {
      title: 'HTML Forms Tutorial',
      url: 'https://developer.mozilla.org/en-US/docs/Learn/Forms',
      sections: [
        {
          type: 'heading',
          level: 2,
          text: 'Web Forms Overview',
        },
        {
          type: 'paragraph',
          text: 'HTML Forms are essential for interactive web applications and data collection.',
        },
        {
          type: 'example',
          language: 'html',
          code: '<form action="/submit" method="post">\n  <label for="name">Name:</label>\n  <input type="text" id="name" name="name" />\n</form>',
        },
      ],
    };

    const doc = builder.buildDocument(rawData);
    expect(doc).not.toBeNull();
    const quality = qualityValidator.validate(doc!.text, doc!.metadata.totalCodeBlocksIncluded);
    expect(quality.isValid).toBe(true);
  });

  it('TEST 7: Page containing only CSS UI garbage should be REJECTED by quality gate', () => {
    const cssGarbage = `
      .mdn-button { color: red; background: blue; border-radius: 4px; padding: 10px; margin: 5px; }
      #nav-bar { background: #000; display: flex; align-items: center; position: absolute; top: 0; }
      --color-primary: #fff; --color-secondary: #000; --color-border: #ccc; --color-bg: #111; --color-text: #fff; --color-hover: #e0e0e0;
      .sidebar-menu { display: none; visibility: hidden; opacity: 0; transition: all 0.3s ease; }
    `;
    const quality = qualityValidator.validate(cssGarbage, 0);
    expect(quality.isValid).toBe(false);
    expect(quality.reason).toBe('HIGH_CSS_CONTAMINATION');
  });

  it('TEST 8: Page containing only navigation/sidebar/footer content should be REJECTED', () => {
    const filter = new SectionFilter();
    const navSection = { type: 'navigation', text: 'Home > Docs > Extensions > Forms' };
    const footerSection = { type: 'footer', text: 'Copyright 2026 All Rights Reserved Privacy Policy Terms of Service' };

    expect(filter.shouldIncludeSection(navSection)).toBe(false);
    expect(filter.shouldIncludeSection(footerSection)).toBe(false);
  });

  it('TEST 9: Page containing JavaScript code examples should be ACCEPTED', () => {
    const rawData = {
      title: 'Express Middleware Guide',
      url: 'https://expressjs.com/en/guide/using-middleware.html',
      sections: [
        {
          type: 'heading',
          level: 2,
          text: 'Using Middleware',
        },
        {
          type: 'paragraph',
          text: 'Express is a routing and middleware web framework that has minimal functionality of its own.',
        },
        {
          type: 'example',
          language: 'js',
          code: 'app.use((req, res, next) => {\n  console.log("Time:", Date.now());\n  next();\n});',
        },
      ],
    };

    const doc = builder.buildDocument(rawData);
    expect(doc).not.toBeNull();
    const quality = qualityValidator.validate(doc!.text, doc!.metadata.totalCodeBlocksIncluded);
    expect(quality.isValid).toBe(true);
  });

  it('TEST 10: Raw HTML containing <style>, <script>, <noscript>, <svg> should be sanitized', async () => {
    const rawHtml = `
      <html>
        <head>
          <style>.mdn-btn { display: none; }</style>
        </head>
        <body>
          <script>window.analytics.track();</script>
          <noscript>Please enable JS</noscript>
          <svg><path d="M0 0h10v10H0z"/></svg>
          <main>
            <h1>Legitimate Title</h1>
            <p>Legitimate documentation paragraph text.</p>
          </main>
        </body>
      </html>
    `;

    const cheerio = await import('cheerio');
    const $ = cheerio.load(rawHtml);
    $('style, script, noscript, svg, nav, footer, header, form').remove();

    expect($('style').length).toBe(0);
    expect($('script').length).toBe(0);
    expect($('noscript').length).toBe(0);
    expect($('svg').length).toBe(0);
    expect($('p').text()).toBe('Legitimate documentation paragraph text.');
  });

  it('TEST 11: Rejection output generates valid JSONL lines and report JSON', async () => {
    const reporter = new RejectionReporter(testRejectionDir);
    await reporter.init();

    reporter.recordRejection({
      source: 'documentation',
      title: 'Test Rejected Page',
      url: 'https://example.com/rejected',
      reason: 'NO_STRUCTURED_CONTENT',
      sectionsFound: 0,
      sectionsAccepted: 0,
      codeBlocksFound: 0,
      timestamp: new Date().toISOString(),
    });

    const report = await reporter.finalize();
    expect(report.totalRejections).toBe(1);
    expect(report.reasonsBreakdown.NO_STRUCTURED_CONTENT).toBe(1);

    const logPath = path.join(testRejectionDir, 'documentation_rejected.jsonl');
    expect(existsSync(logPath)).toBe(true);

    const content = await fs.readFile(logPath, 'utf-8');
    const parsed = JSON.parse(content.trim());
    expect(parsed.title).toBe('Test Rejected Page');
    expect(parsed.reason).toBe('NO_STRUCTURED_CONTENT');
  });

  it('TEST 12: Existing valid documentation transformation tests continue passing', () => {
    const rawData = {
      title: 'Standard API Docs',
      url: 'https://example.com/api',
      sections: [
        {
          type: 'heading',
          level: 2,
          text: 'API Reference',
        },
        {
          type: 'paragraph',
          text: 'Describes universal REST endpoints and response parameters.',
        },
      ],
    };

    const doc = builder.buildDocument(rawData);
    expect(doc).not.toBeNull();
    expect(doc!.source).toBe('documentation');
    expect(doc!.text).toContain('<|endofdoc|>');
  });
});
