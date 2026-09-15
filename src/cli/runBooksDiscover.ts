import '../utils/polyfill.js';
import * as fs from 'node:fs/promises';
import { DiscoveryEngine } from '../discovery/books/discoveryEngine.js';
import { DiscoveryConfigSchema, type DiscoveryConfig } from '../discovery/books/types.js';

interface CliParsedArgs {
  sources: string[];
  tags: string[];
  configPath?: string;
  maxDepth?: number;
  maxPages?: number;
  maxBooks?: number;
  requestDelayMs?: number;
  requestTimeoutMs?: number;
  concurrency?: number;
  outputFile?: string;
  allowedDomains: string[];
  appendToConfig: boolean;
  cleanCache: boolean;
}

function parseCliArgs(args: string[]): CliParsedArgs {
  const parsed: CliParsedArgs = {
    sources: [],
    tags: [],
    allowedDomains: [],
    appendToConfig: false,
    cleanCache: false,
  };

  for (let i = 0; i < args.length; i++) {
    const arg = args[i];

    if (arg === '--source' || arg === '-s') {
      if (args[i + 1] && !args[i + 1].startsWith('-')) {
        parsed.sources.push(args[++i]);
      }
    } else if (arg === '--tag' || arg === '--topic' || arg === '-t') {
      if (args[i + 1] && !args[i + 1].startsWith('-')) {
        const val = args[++i];
        val.split(',').forEach((t) => parsed.tags.push(t.trim()));
      }
    } else if (arg === '--config' || arg === '-c') {
      if (args[i + 1] && !args[i + 1].startsWith('-')) {
        parsed.configPath = args[++i];
      }
    } else if (arg === '--max-depth' || arg === '-d') {
      if (args[i + 1]) parsed.maxDepth = parseInt(args[++i], 10);
    } else if (arg === '--max-pages' || arg === '-p') {
      if (args[i + 1]) parsed.maxPages = parseInt(args[++i], 10);
    } else if (arg === '--max-books' || arg === '-b') {
      if (args[i + 1]) parsed.maxBooks = parseInt(args[++i], 10);
    } else if (arg === '--delay') {
      if (args[i + 1]) parsed.requestDelayMs = parseInt(args[++i], 10);
    } else if (arg === '--timeout') {
      if (args[i + 1]) parsed.requestTimeoutMs = parseInt(args[++i], 10);
    } else if (arg === '--concurrency') {
      if (args[i + 1]) parsed.concurrency = parseInt(args[++i], 10);
    } else if (arg === '--output' || arg === '-o') {
      if (args[i + 1]) parsed.outputFile = args[++i];
    } else if (arg === '--allowed-domain') {
      if (args[i + 1]) parsed.allowedDomains.push(args[++i]);
    } else if (arg === '--append' || arg === '--append-to-config') {
      parsed.appendToConfig = true;
    } else if (arg === '--clean-cache' || arg === '--fresh') {
      parsed.cleanCache = true;
    }
  }

  return parsed;
}

async function loadConfigFromDisk(configPath: string): Promise<Partial<DiscoveryConfig>> {
  try {
    const raw = await fs.readFile(configPath, 'utf-8');
    return JSON.parse(raw);
  } catch (err: any) {
    console.error(`[DISCOVERY] ❌ Error loading configuration file "${configPath}": ${err.message}`);
    process.exit(1);
  }
}

async function appendBooksToConfig(discoveredBooks: any[], configPath: string = 'config/json/books.json'): Promise<number> {
  const candidatePaths = [
    configPath,
    configPath.includes('config/json/') ? configPath.replace('config/json/', 'config/') : configPath.replace('config/', 'config/json/'),
  ];
  let effectivePath = configPath;
  for (const p of candidatePaths) {
    try {
      await fs.access(p);
      effectivePath = p;
      break;
    } catch {}
  }

  try {
    const raw = await fs.readFile(effectivePath, 'utf-8');
    const config = JSON.parse(raw);
    const existing = config.remoteLinks || [];

    const existingUrls = new Set<string>();
    for (const e of existing) {
      if (typeof e === 'string') existingUrls.add(e);
      else if (typeof e === 'object' && Array.isArray(e.volumes)) {
        for (const v of e.volumes) {
          existingUrls.add(typeof v === 'string' ? v : v.url);
        }
      }
    }

    let addedCount = 0;
    for (const b of discoveredBooks) {
      if (!existingUrls.has(b.url)) {
        existing.push(b.url);
        existingUrls.add(b.url);
        addedCount++;
      }
    }

    config.remoteLinks = existing;
    await fs.writeFile(effectivePath, JSON.stringify(config, null, 2), 'utf-8');
    return addedCount;
  } catch (err: any) {
    console.error(`[DISCOVERY] ⚠️ Failed to append to "${effectivePath}": ${err.message}`);
    return 0;
  }
}

async function main() {
  const cliArgs = parseCliArgs(process.argv.slice(2));

  let configToLoad = cliArgs.configPath;
  if (!configToLoad && cliArgs.sources.length === 0) {
    // Automatically fallback to config/json/book_discovery.json (or config/book_discovery.json) if present
    const candidatePaths = [
      'config/json/book_discovery.json',
      'config/book_discovery.json',
      'config/json/books_discovery.json',
      'config/books_discovery.json',
      'config/json/discovery.json',
      'config/discovery.json',
    ];
    for (const p of candidatePaths) {
      try {
        await fs.access(p);
        configToLoad = p;
        break;
      } catch {
        // continue
      }
    }
  }

  let baseConfig: Partial<DiscoveryConfig> = {};
  if (configToLoad) {
    baseConfig = await loadConfigFromDisk(configToLoad);
  }

  const mergedSources = [
    ...(baseConfig.sources || []),
    ...cliArgs.sources,
  ];

  const mergedTags = [
    ...(baseConfig.tags || []),
    ...(baseConfig.topics || []),
    ...cliArgs.tags,
  ];

  if (mergedSources.length === 0 && mergedTags.length === 0) {
    console.error(`
[DISCOVERY] ❌ Error: No source URLs or tags provided!

Usage:
  npm run books:discover
  npm run books:discover -- --tag "computer-science" --tag "physics"
  npm run books:discover -- --config config/book_discovery.json
`);
    process.exit(1);
  }

  const rawConfig = {
    ...baseConfig,
    sources: mergedSources,
    tags: mergedTags,
    maxDepth: cliArgs.maxDepth ?? baseConfig.maxDepth ?? 3,
    maxPages: cliArgs.maxPages ?? baseConfig.maxPages ?? 100,
    maxBooks: cliArgs.maxBooks ?? baseConfig.maxBooks ?? 500,
    requestDelayMs: cliArgs.requestDelayMs ?? baseConfig.requestDelayMs ?? 500,
    requestTimeoutMs: cliArgs.requestTimeoutMs ?? baseConfig.requestTimeoutMs ?? 20000,
    concurrency: cliArgs.concurrency ?? baseConfig.concurrency ?? 4,
    outputFile: cliArgs.outputFile ?? baseConfig.outputFile ?? 'output/discovered/books.json',
    allowedDomains: [
      ...(baseConfig.allowedDomains || []),
      ...cliArgs.allowedDomains,
    ],
  };

  const parsedConfig = DiscoveryConfigSchema.parse(rawConfig);
  const engine = new DiscoveryEngine(parsedConfig);

  if (cliArgs.cleanCache) {
    console.log('[DISCOVERY] 🧹 Clearing discovery cache in .cache/discovered...');
    await engine.clearCache();
  }

  const summary = await engine.run();

  if (cliArgs.appendToConfig && summary.newBooks > 0) {
    const appended = await appendBooksToConfig(summary.discoveredBooks, parsedConfig.existingBooksConfigPath);
    console.log(`[DISCOVERY] 📥 Automatically appended ${appended} new book(s) to "${parsedConfig.existingBooksConfigPath}"`);
  }

  console.log(`[DISCOVERY] Finished successfully: ${summary.newBooks} new book(s) discovered.`);
}

main().catch((err) => {
  console.error(`[DISCOVERY] Fatal error: ${err.message || String(err)}`);
  process.exit(1);
});

