import { z } from 'zod';
import type { CheerioAPI } from 'cheerio';
import { Plugin } from './plugin.js';
import { CrawledPage } from '../types/index.js';

export const GeneratorSchema = z.object({
  brand: z.string().min(1),
  model: z.string().min(1),
  type: z.enum(['product', 'video', 'guide', 'news', 'page']),
  fuel: z.string().nullable().optional(),
  power: z.string().nullable().optional(),
  url: z.string().url(),
});

export type GeneratorData = z.infer<typeof GeneratorSchema>;

/**
 * GeneratorPlugin responsibility:
 * Decides whether a page is a generator product page via multi-signal heuristics (`canExtract`),
 * and extracts structured generator specifications (`extract`).
 */
export class GeneratorPlugin implements Plugin<GeneratorData> {
  readonly name = 'GeneratorPlugin';

  /**
   * Multi-signal heuristic classification:
   * Evaluates URL patterns, DOM layout elements, metadata tags, spec tables, and technical specs
   * to determine whether the page represents a genuine generator product.
   */
  canExtract(page: CrawledPage, $: CheerioAPI): boolean {
    if (page.status !== 200 || !page.html) return false;

    const lowerUrl = page.url.toLowerCase();

    // 1. HARD REJECTIONS: Non-product pages
    const nonProductPaths = [
      '/buying-guide',
      '/anti-fake-system',
      '/after-sales-service',
      '/faqs',
      '/manual-downloads',
      '/videos',
      '/news',
      '/contact',
      '/about',
      '/brand',
    ];

    if (nonProductPaths.some((path) => lowerUrl.includes(path))) {
      return false;
    }

    // Exclude root homepage
    try {
      const urlObj = new URL(page.url);
      if (urlObj.pathname === '/' || urlObj.pathname === '/index.html' || urlObj.pathname === '') {
        return false;
      }
      // Exclude general listing pages without specific product slug
      if (urlObj.pathname === '/product' || urlObj.pathname === '/products') {
        return false;
      }
    } catch {
      // Invalid URL format
      return false;
    }

    // 2. MULTI-SIGNAL SCORING
    let score = 0;

    // Signal A: URL path matches individual product pattern (e.g. /products/spg3000-24)
    if (/\/products?\/[a-z0-9-]+/i.test(lowerUrl) || lowerUrl.includes('/item/')) {
      score += 3;
    }

    // Signal B: OpenGraph or Schema.org product metadata
    const ogType = $('meta[property="og:type"]').attr('content');
    if (ogType === 'product') {
      score += 2;
    }

    // Signal C: Technical specs table, specs list, or parameter terms
    const hasSpecTable =
      $('.product-specs, .tech-specs, .specifications, table, .product-parameters, .param-list').length > 0;
    const hasSpecTerms =
      $('th, td, dt, dd, .spec-item').text().match(/\b(power|rated output|displacement|fuel tank|voltage|frequency|engine|model)\b/i) !== null;

    if (hasSpecTable && hasSpecTerms) {
      score += 2;
    }

    // Signal D: Presence of power ratings (e.g. 2.8kW, 6000W, 16.0KVA)
    const bodyText = $('body').text();
    const hasPowerRating = /\b\d+(?:\.\d+)?\s*(?:KW|KVA|W|Watts|kW|kVA)\b/i.test(bodyText);
    if (hasPowerRating) {
      score += 2;
    }

    // Signal E: Presence of generator fuel type (e.g. Petrol, Diesel, Gasoline)
    const hasFuelType = /\b(Petrol|Diesel|Dual Fuel|Gasoline|LPG)\b/i.test(bodyText);
    if (hasFuelType) {
      score += 1;
    }

    // Signal F: Breadcrumbs indicating product hierarchy
    const hasBreadcrumb = $('.breadcrumb, [aria-label="breadcrumb"]').length > 0;
    if (hasBreadcrumb) {
      score += 1;
    }

    // Strong evidence threshold
    return score >= 4;
  }

  extract(page: CrawledPage, $: CheerioAPI): GeneratorData | null {
    // 1. Determine Page Category Type
    const lowerUrl = page.url.toLowerCase();
    let type: GeneratorData['type'] = 'page';

    if (lowerUrl.includes('/product') || lowerUrl.includes('/item/')) {
      type = 'product';
    } else if (lowerUrl.includes('/videos/')) {
      type = 'video';
    } else if (lowerUrl.includes('/news')) {
      type = 'news';
    } else if (lowerUrl.includes('guide') || lowerUrl.includes('faq') || lowerUrl.includes('service')) {
      type = 'guide';
    }

    // 2. Extract and Clean Model / Page Title
    const rawTitle = $('.product-title, h1, h2.title').first().text().trim() || page.title || '';
    const model = rawTitle.split('|')[0].trim();

    if (!model) return null;

    // 3. Extract Brand
    const brand = $('meta[property="og:site_name"]').attr('content') || 'FIRMAN';

    // 4. Extract Fuel and Power
    let fuel: string | null = null;
    let power: string | null = null;

    const bodyText = $('body').text();

    const fuelMatch = bodyText.match(/\b(Petrol|Diesel|Dual Fuel|Gasoline|LPG)\b/i);
    if (fuelMatch) {
      fuel = fuelMatch[1];
    }

    const powerMatch = bodyText.match(/\b(\d+(?:\.\d+)?\s*(?:KW|KVA|W|Watts|kW|kVA))\b/i);
    if (powerMatch) {
      power = powerMatch[1];
    }

    return {
      brand,
      model,
      type,
      fuel,
      power,
      url: page.url,
    };
  }
}
