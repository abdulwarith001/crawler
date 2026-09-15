import '../utils/polyfill.js';
import * as fs from 'node:fs/promises';
import * as path from 'node:path';

interface CliArgs {
  inputFile: string;
  configFile: string;
  dryRun: boolean;
}

function parseArgs(args: string[]): CliArgs {
  const parsed: CliArgs = {
    inputFile: 'output/discovered/books.json',
    configFile: 'config/json/books.json',
    dryRun: false,
  };

  for (let i = 0; i < args.length; i++) {
    const arg = args[i];
    if (arg === '--input' || arg === '-i') {
      if (args[i + 1] && !args[i + 1].startsWith('-')) {
        parsed.inputFile = args[++i];
      }
    } else if (arg === '--config' || arg === '-c') {
      if (args[i + 1] && !args[i + 1].startsWith('-')) {
        parsed.configFile = args[++i];
      }
    } else if (arg === '--dry-run') {
      parsed.dryRun = true;
    }
  }

  return parsed;
}

function normalizeUrl(rawUrl: string): string {
  try {
    const parsed = new URL(rawUrl);
    parsed.protocol = parsed.protocol.toLowerCase();
    parsed.hostname = parsed.hostname.toLowerCase();

    // Canonical Gutenberg ID normalization
    const gbMatch = rawUrl.match(/gutenberg\.org\/(?:cache\/epub|files|ebooks)\/(\d+)/i);
    if (gbMatch) {
      return `gutenberg:ebook:${gbMatch[1]}`;
    }

    const tracking = ['utm_source', 'utm_medium', 'utm_campaign', 'ref', 'source'];
    for (const t of tracking) parsed.searchParams.delete(t);
    parsed.hash = '';
    let res = parsed.toString();
    if (res.endsWith('/') && parsed.pathname !== '/') res = res.slice(0, -1);
    return res;
  } catch {
    return rawUrl.trim().toLowerCase();
  }
}

async function main() {
  const cliArgs = parseArgs(process.argv.slice(2));

  console.log('\n========================================');
  console.log('  Append Discovered Books to Catalog');
  console.log('========================================');
  console.log(`  Discovered Input File : "${cliArgs.inputFile}"`);
  console.log(`  Target Books Config   : "${cliArgs.configFile}"`);
  if (cliArgs.dryRun) {
    console.log('  Mode                  : DRY RUN (No changes will be saved)');
  }
  console.log('========================================\n');

  // 1. Read Discovered Books
  let discoveredBooks: any[] = [];
  try {
    const raw = await fs.readFile(cliArgs.inputFile, 'utf-8');
    discoveredBooks = JSON.parse(raw);
  } catch (err: any) {
    console.error(`[BOOKS APPEND] ❌ Error reading discovered books file "${cliArgs.inputFile}": ${err.message}`);
    process.exit(1);
  }

  if (!Array.isArray(discoveredBooks) || discoveredBooks.length === 0) {
    console.log(`[BOOKS APPEND] ℹ️ No discovered books found in "${cliArgs.inputFile}". Nothing to append.`);
    return;
  }

  console.log(`[BOOKS APPEND] Found ${discoveredBooks.length} discovered book(s) in "${cliArgs.inputFile}".`);

  // 2. Read Target Books Config
  let booksConfig: any = { remoteLinks: [], localSources: [] };
  const targetCandidates = [
    cliArgs.configFile,
    cliArgs.configFile.includes('config/json/')
      ? cliArgs.configFile.replace('config/json/', 'config/')
      : cliArgs.configFile.replace('config/', 'config/json/'),
  ];
  let effectiveConfigFile = cliArgs.configFile;
  for (const candidate of targetCandidates) {
    try {
      await fs.access(candidate);
      effectiveConfigFile = candidate;
      break;
    } catch {}
  }

  try {
    const raw = await fs.readFile(effectiveConfigFile, 'utf-8');
    booksConfig = JSON.parse(raw);
    cliArgs.configFile = effectiveConfigFile;
  } catch (err: any) {
    console.warn(`[BOOKS APPEND] ⚠️ Config "${effectiveConfigFile}" does not exist. Creating a new one.`);
  }

  const existingLinks = booksConfig.remoteLinks || [];
  const existingNormalized = new Set<string>();

  for (const entry of existingLinks) {
    if (typeof entry === 'string') {
      existingNormalized.add(normalizeUrl(entry));
    } else if (typeof entry === 'object' && Array.isArray(entry.volumes)) {
      for (const vol of entry.volumes) {
        const vUrl = typeof vol === 'string' ? vol : vol.url;
        if (vUrl) existingNormalized.add(normalizeUrl(vUrl));
      }
    }
  }

  // 3. Filter New Books to Append
  const toAppend: string[] = [];
  for (const book of discoveredBooks) {
    const url = typeof book === 'string' ? book : book.url;
    if (!url) continue;

    const norm = normalizeUrl(url);
    if (!existingNormalized.has(norm)) {
      toAppend.push(url);
      existingNormalized.add(norm);
      const title = typeof book === 'object' && book.title ? book.title : path.basename(url);
      console.log(`  + [NEW] "${title}" -> ${url}`);
    } else {
      const title = typeof book === 'object' && book.title ? book.title : path.basename(url);
      console.log(`  - [SKIP DUPLICATE] "${title}"`);
    }
  }

  console.log(`\n[BOOKS APPEND] Summary: ${toAppend.length} new book(s) ready to append (${discoveredBooks.length - toAppend.length} duplicates skipped).`);

  if (toAppend.length === 0) {
    console.log(`[BOOKS APPEND] ℹ️ All books in "${cliArgs.inputFile}" are already in "${cliArgs.configFile}".`);
    return;
  }

  if (cliArgs.dryRun) {
    console.log(`[BOOKS APPEND] 🔍 Dry run complete. "${cliArgs.configFile}" was not modified.`);
    return;
  }

  // 4. Append and Save Config
  booksConfig.remoteLinks = [...existingLinks, ...toAppend];
  await fs.writeFile(cliArgs.configFile, JSON.stringify(booksConfig, null, 2), 'utf-8');

  console.log(`[BOOKS APPEND] ✅ Successfully appended ${toAppend.length} new book(s) to "${cliArgs.configFile}". Total catalog books: ${booksConfig.remoteLinks.length}\n`);
}

main().catch((err) => {
  console.error(`[BOOKS APPEND] Fatal error: ${err.message || String(err)}`);
  process.exit(1);
});
