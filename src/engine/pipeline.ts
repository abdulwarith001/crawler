import * as cheerio from 'cheerio';
import { z } from 'zod';
import { Plugin } from '../plugins/plugin.js';
import { CrawledPage } from '../types/index.js';
import { RecordValidator } from '../validation/schemas.js';

export interface PipelinePageResult<T> {
  pageUrl: string;
  status: 'extracted' | 'skipped' | 'invalid' | 'no_html';
  record?: T;
  error?: string;
}

/**
 * ExtractionPipeline responsibility:
 * Single-page processing pipeline: HTML loading -> DOM parsing ($) -> Plugin routing -> Extraction -> Validation.
 */
export class ExtractionPipeline<T = unknown> {
  /**
   * Processes a single CrawledPage through the extraction & validation steps.
   *
   * @param page CrawledPage instance
   * @param plugin Targeted plugin
   * @param schema Optional Zod schema for record validation
   */
  async processPage(
    page: CrawledPage,
    plugin: Plugin<T>,
    schema?: z.ZodType<T>
  ): Promise<PipelinePageResult<T>> {
    // 1. Check if page contains valid HTML text
    if (!page.html || typeof page.html !== 'string' || page.html.trim() === '') {
      return { pageUrl: page.url, status: 'no_html', error: 'Page HTML is missing or empty' };
    }

    try {
      // 2. Load HTML into Cheerio DOM once
      const $ = cheerio.load(page.html);

      // 3. Ask plugin if this page is supported using page metadata and Cheerio DOM $
      if (!plugin.canExtract(page, $)) {
        return { pageUrl: page.url, status: 'skipped' };
      }

      // 4. Execute target plugin extraction
      const rawExtracted = await plugin.extract(page, $);

      if (rawExtracted === null || rawExtracted === undefined) {
        return { pageUrl: page.url, status: 'skipped', error: 'Plugin returned null/undefined' };
      }

      // 5. Validate extracted record structure using Zod
      const validation = RecordValidator.validate<T>(rawExtracted, schema);
      if (!validation.success || !validation.data) {
        return {
          pageUrl: page.url,
          status: 'invalid',
          error: validation.error || 'Record validation failed',
        };
      }

      return {
        pageUrl: page.url,
        status: 'extracted',
        record: validation.data,
      };
    } catch (err: unknown) {
      const errorMessage = err instanceof Error ? err.message : String(err);
      return {
        pageUrl: page.url,
        status: 'skipped',
        error: `Plugin extraction error: ${errorMessage}`,
      };
    }
  }
}
