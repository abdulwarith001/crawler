import { parseCliArgs } from './args.js';
import { WebCrawler } from '../crawler/crawler.js';

/**
 * Stage 1 CLI Entry Point: Web Crawler
 * Command: npm run crawl -- [seedUrl]
 * Options: --seed=... --depth=3 --maxPages=50 --scopedPath (or -sp)
 */
async function main() {
  const cliArgs = parseCliArgs();

  const seedUrl = cliArgs.seed || cliArgs.positional[0] || 'https://www.sumecfirman.com/';
  const maxDepth = cliArgs.depth !== undefined ? cliArgs.depth : 4;
  const maxPages = cliArgs.maxPages !== undefined ? cliArgs.maxPages : 150;

  // Auto-detect subpath scoping if seed contains a deep path (e.g. /en-US/docs/Web/JavaScript)
  let autoScoped = false;
  try {
    const u = new URL(seedUrl);
    autoScoped = u.pathname.length > 1;
  } catch {}

  const scopedPathOnly = cliArgs.scopedPath !== undefined ? cliArgs.scopedPath : autoScoped;

  console.log('🕷️ STAGE 1: RUNNING WEB CRAWLER...');
  if (scopedPathOnly) {
    console.log(`🎯 Path Scoping ACTIVE: Restricting crawl to "${seedUrl}" prefix.`);
  }

  const crawler = new WebCrawler({
    seedUrls: [seedUrl],
    maxDepth,
    maxPages,
    concurrency: 5,
    requestDelay: 500,
    sameDomainOnly: true,
    scopedPathOnly,
    respectRobotsTxt: false,
    saveHtml: true,
  });

  const pages = await crawler.crawl();
  console.log(`✅ Crawled ${pages.length} pages successfully!`);
}

main().catch((err) => {
  console.error('❌ Crawl error:', err);
  process.exit(1);
});
