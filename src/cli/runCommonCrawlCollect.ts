import '../utils/polyfill.js';
import fs from 'fs/promises';
import path from 'path';
import { CommonCrawlConfigSchema, CommonCrawlConfig } from '../plugins/commoncrawl/types/index.js';
import { CommonCrawlCollector } from '../plugins/commoncrawl/collector/commonCrawlCollector.js';

async function loadConfig(): Promise<CommonCrawlConfig> {
  const candidateConfigPaths = [
    path.resolve('config/json/commoncrawl.json'),
    path.resolve('config/commoncrawl.json'),
  ];
  let fileConfig: any = {};
  for (const configPath of candidateConfigPaths) {
    try {
      const raw = await fs.readFile(configPath, 'utf-8');
      fileConfig = JSON.parse(raw);
      break;
    } catch {
      // defaults
    }
  }

  // CLI Arguments Override
  const args = process.argv.slice(2);
  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--concurrency' && args[i + 1]) {
      fileConfig.concurrency = parseInt(args[i + 1], 10);
      i++;
    } else if (args[i] === '--target-tokens' && args[i + 1]) {
      fileConfig.targetTokens = parseInt(args[i + 1], 10);
      i++;
    } else if (args[i] === '--max-files' && args[i + 1]) {
      fileConfig.maxWetFiles = parseInt(args[i + 1], 10);
      i++;
    } else if (args[i] === '--crawl-id' && args[i + 1]) {
      fileConfig.crawlId = args[i + 1];
      i++;
    } else if (args[i] === '--output-dir' && args[i + 1]) {
      fileConfig.outputDir = args[i + 1];
      i++;
    }
  }

  return CommonCrawlConfigSchema.parse(fileConfig);
}

async function main() {
  const config = await loadConfig();
  const collector = new CommonCrawlCollector(config);
  await collector.collectAll((msg) => console.log(msg));
}

main().catch((err) => {
  console.error('[CLI Error]', err);
  process.exit(1);
});
