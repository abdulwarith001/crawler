import '../utils/polyfill.js';
import fs from 'node:fs/promises';
import path from 'node:path';
import { WikipediaCollector } from '../plugins/wikipedia/wikipediaCollector.js';

async function main() {
  const args = process.argv.slice(2);
  const centralConfigPath = (await fileExists(path.join('config', 'json', 'wikipedia.json')))
    ? path.join('config', 'json', 'wikipedia.json')
    : path.join('config', 'wikipedia.json');
  const pluginDefaultPath = path.join('src', 'plugins', 'wikipedia', 'seeds.json');

  const collector = new WikipediaCollector();

  if (await fileExists(centralConfigPath)) {
    console.log(`[CLI] Loading Wikipedia Collector configuration from "${centralConfigPath}"...`);
    const content = await fs.readFile(centralConfigPath, 'utf-8');
    const parsed = JSON.parse(content);

    await collector.collect(parsed, (msg: string) => console.log(msg));
  } else {
    let inputArg = args[0];
    if (!inputArg && (await fileExists(pluginDefaultPath))) {
      inputArg = pluginDefaultPath;
    }

    const maxPages = args[1] ? parseInt(args[1], 10) : 30;
    const maxDepth = args[2] ? parseInt(args[2], 10) : 2;

    let seeds: string[] = ['Artificial intelligence'];
    if (inputArg && (await fileExists(inputArg))) {
      console.log(`[CLI] Reading seed topic list from file: "${inputArg}"...`);
      const content = await fs.readFile(inputArg, 'utf-8');
      seeds = JSON.parse(content) as string[];
    } else if (inputArg) {
      seeds = [inputArg];
    }

    await collector.collect(
      {
        seeds,
        maxPages,
        maxDepth,
      },
      (msg: string) => console.log(msg)
    );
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
