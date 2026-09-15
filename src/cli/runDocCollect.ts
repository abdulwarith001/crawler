import '../utils/polyfill.js';
import fs from 'node:fs/promises';
import path from 'node:path';
import { DocumentationCollector } from '../plugins/documentation/documentationCollector.js';

async function main() {
  const args = process.argv.slice(2);
  const centralConfigPath = (await fileExists(path.join('config', 'json', 'documentation.json')))
    ? path.join('config', 'json', 'documentation.json')
    : path.join('config', 'documentation.json');
  const pluginDefaultPath = path.join('src', 'plugins', 'documentation', 'docs.json');

  const collector = new DocumentationCollector();

  if (await fileExists(centralConfigPath)) {
    console.log(`[CLI] Loading Documentation Collector configuration from "${centralConfigPath}"...`);
    const content = await fs.readFile(centralConfigPath, 'utf-8');
    const parsed = JSON.parse(content);

    const sites: string[] = Array.isArray(parsed.sites) ? parsed.sites : Array.isArray(parsed) ? parsed : ['https://expressjs.com'];
    const maxPages = parsed.maxPages ?? 500;
    const maxDepth = parsed.maxDepth ?? 6;
    const isFresh = parsed.fresh ?? false;
    const requestDelayMs = parsed.requestDelayMs ?? 50;
    const concurrency = parsed.concurrency ?? 16;
    const siteConcurrency = parsed.siteConcurrency ?? 6;

    await collector.collectBatch(
      sites,
      {
        maxPages,
        maxDepth,
        fresh: isFresh,
        requestDelayMs,
        concurrency,
        siteConcurrency,
      },
      (msg) => console.log(msg)
    );
  } else {
    const isFresh = args.includes('--fresh');
    const cleanArgs = args.filter((a) => a !== '--fresh');
    let inputArg = cleanArgs[0];

    if (!inputArg && (await fileExists(pluginDefaultPath))) {
      inputArg = pluginDefaultPath;
    }

    const maxPages = cleanArgs[1] ? parseInt(cleanArgs[1], 10) : 50;
    const maxDepth = cleanArgs[2] ? parseInt(cleanArgs[2], 10) : 5;

    if (inputArg && (await fileExists(inputArg))) {
      console.log(`[CLI] Reading documentation site list from file: "${inputArg}"...`);
      const content = await fs.readFile(inputArg, 'utf-8');
      const sites = JSON.parse(content) as string[];

      await collector.collectBatch(
        sites,
        {
          maxPages,
          maxDepth,
          fresh: isFresh,
          requestDelayMs: 100,
        },
        (msg) => console.log(msg)
      );
    } else {
      const seedUrl = inputArg || 'https://expressjs.com';
      console.log(`[CLI] Launching Documentation Collector for seed: "${seedUrl}"...`);

      await collector.collect(
        {
          seedUrl,
          maxPages,
          maxDepth,
          fresh: isFresh,
        },
        (msg) => console.log(msg)
      );
    }
  }
}

async function fileExists(filePath: string): Promise<boolean> {
  try {
    const stat = await fs.stat(filePath);
    return stat.isFile();
  } catch {
    return false;
  }
}

main().catch((err) => {
  console.error('[CLI Error]', err);
  process.exit(1);
});
