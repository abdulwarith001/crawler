import '../utils/polyfill.js';
import fs from 'fs/promises';
import { RedditCollector } from '../plugins/reddit/collector/redditCollector.js';
import { RedditConfigSchema } from '../plugins/reddit/types/index.js';

async function main() {
  const args = process.argv.slice(2);
  const configPath = args[0] || 'config/reddit.json';

  console.log(`[CLI] Launching Reddit Harvesting with config: "${configPath}"...`);

  let configData: any = {};
  try {
    const raw = await fs.readFile(configPath, 'utf-8');
    configData = JSON.parse(raw);
  } catch (err: any) {
    console.warn(`[CLI] Could not read "${configPath}", using default settings.`);
    configData = { subreddits: ['MachineLearning', 'programming', 'AskScience', 'math', 'philosophy'] };
  }

  const parsedConfig = RedditConfigSchema.parse(configData);
  const collector = new RedditCollector(parsedConfig);
  await collector.collectAll((msg) => console.log(msg));
}

main().catch((err) => {
  console.error('[CLI Error]', err);
  process.exit(1);
});
