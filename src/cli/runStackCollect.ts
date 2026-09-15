import '../utils/polyfill.js';
import fs from 'node:fs/promises';
import path from 'node:path';
import { StackOverflowCollector } from '../plugins/stackoverflow/stackOverflowCollector.js';

async function loadEnvFile() {
  const envCandidates = [
    path.join(process.cwd(), '.env'),
    path.join(process.cwd(), 'env.txt'),
    path.join(process.cwd(), 'config', 'json', 'keys.json'),
    path.join(process.cwd(), 'config', 'keys.json'),
    path.join(process.cwd(), 'config', 'json', 'env.json'),
    path.join(process.cwd(), 'config', 'env.json'),
  ];

  for (const envPath of envCandidates) {
    try {
      const content = await fs.readFile(envPath, 'utf-8');
      if (envPath.endsWith('.json')) {
        const parsed = JSON.parse(content);
        if (parsed.STACK_EXCHANGE_KEY && !process.env.STACK_EXCHANGE_KEY) {
          process.env.STACK_EXCHANGE_KEY = parsed.STACK_EXCHANGE_KEY;
        }
        if (parsed.stackExchangeKey && !process.env.STACK_EXCHANGE_KEY) {
          process.env.STACK_EXCHANGE_KEY = parsed.stackExchangeKey;
        }
      } else {
        for (const line of content.split('\n')) {
          const trimmed = line.trim();
          if (trimmed && !trimmed.startsWith('#') && trimmed.includes('=')) {
            const [key, ...valParts] = trimmed.split('=');
            const k = key.trim();
            const v = valParts.join('=').trim().replace(/^["']|["']$/g, '');
            if (k && !process.env[k]) {
              process.env[k] = v;
            }
          }
        }
      }
    } catch {
      // Ignore missing environment file candidates
    }
  }
}

async function main() {
  await loadEnvFile();
  const args = process.argv.slice(2);
  const centralConfigPath = (await fileExists(path.join('config', 'json', 'stackoverflow.json')))
    ? path.join('config', 'json', 'stackoverflow.json')
    : path.join('config', 'stackoverflow.json');
  const pluginDefaultPath = path.join('src', 'plugins', 'stackoverflow', 'tags.json');

  const collector = new StackOverflowCollector();

  if (await fileExists(centralConfigPath)) {
    console.log(`[CLI] Loading StackOverflow Collector configuration from "${centralConfigPath}"...`);
    const content = await fs.readFile(centralConfigPath, 'utf-8');
    const parsed = JSON.parse(content);

    await collector.collect(parsed, (msg: string) => console.log(msg));
  } else {
    let inputArg = args[0];
    if (!inputArg && (await fileExists(pluginDefaultPath))) {
      inputArg = pluginDefaultPath;
    }

    const maxQuestions = args[1] ? parseInt(args[1], 10) : 100;

    let tags: string[] = ['reactjs'];
    if (inputArg && (await fileExists(inputArg))) {
      console.log(`[CLI] Reading tag list from file: "${inputArg}"...`);
      const content = await fs.readFile(inputArg, 'utf-8');
      tags = JSON.parse(content) as string[];
    } else if (inputArg) {
      tags = [inputArg];
    }

    await collector.collect(
      {
        tags,
        maxQuestions,
        pageSize: 50,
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
