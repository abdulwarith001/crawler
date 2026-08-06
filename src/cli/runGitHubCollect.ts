import fs from 'node:fs/promises';
import path from 'node:path';
import { GitHubCollector } from '../plugins/github/githubCollector.js';

async function main() {
  const args = process.argv.slice(2);
  const centralConfigPath = path.join('config', 'github.json');
  const pluginDefaultPath = path.join('src', 'plugins', 'github', 'repos.json');

  let input: unknown;
  let configOverrides: any = {};

  if (await fileExists(centralConfigPath)) {
    console.log(`[CLI] Loading GitHub Collector configuration from "${centralConfigPath}"...`);
    const fileContent = await fs.readFile(centralConfigPath, 'utf-8');
    const parsed = JSON.parse(fileContent);
    input = parsed.repos || parsed.repositories || parsed.repo || parsed;
    configOverrides = parsed;
  } else {
    let inputPath = args[0];
    if (!inputPath) {
      if (await fileExists(pluginDefaultPath)) {
        inputPath = pluginDefaultPath;
      } else {
        inputPath = 'abdulwarith001/always-secure';
      }
    }

    if (await fileExists(inputPath)) {
      console.log(`[CLI] Reading repository list from file: "${inputPath}"...`);
      const fileContent = await fs.readFile(inputPath, 'utf-8');
      input = JSON.parse(fileContent);
    } else {
      input = [inputPath];
    }
  }

  const collector = new GitHubCollector(configOverrides);
  await collector.collect(input, (msg) => console.log(msg));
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
