import '../utils/polyfill.js';
import fs from 'fs/promises';
import path from 'path';
import { GitHubDiscoveryConfigSchema, GitHubDiscoveryConfig } from '../plugins/github/discovery/types/index.js';
import { GitHubDiscoveryEngine } from '../plugins/github/discovery/githubDiscoveryEngine.js';

async function loadConfig(): Promise<GitHubDiscoveryConfig> {
  const configPath = path.resolve('config/github_discovery.json');
  let fileConfig: any = {};
  try {
    const raw = await fs.readFile(configPath, 'utf-8');
    fileConfig = JSON.parse(raw);
  } catch {
    // defaults
  }
  return GitHubDiscoveryConfigSchema.parse(fileConfig);
}

async function main() {
  const config = await loadConfig();
  const args = process.argv.slice(2);
  const externalManifest = args[0] && args[0].endsWith('.jsonl') ? args[0] : undefined;

  const engine = new GitHubDiscoveryEngine(config);
  await engine.runDiscovery(externalManifest, (msg) => console.log(msg));
}

main().catch((err) => {
  console.error('[CLI Error]', err);
  process.exit(1);
});
