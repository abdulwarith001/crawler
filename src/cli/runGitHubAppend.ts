import '../utils/polyfill.js';
import fs from 'fs/promises';
import path from 'path';

async function main() {
  const selectedPath = path.resolve('output/github/selected.jsonl');
  const candidateConfigPaths = [
    path.resolve('config/json/github.json'),
    path.resolve('config/github.json'),
  ];
  let configPath = candidateConfigPaths[0];
  for (const p of candidateConfigPaths) {
    try {
      await fs.access(p);
      configPath = p;
      break;
    } catch {}
  }

  console.log('[CLI] Running GitHub Append Workflow...');

  // 1. Read selected.jsonl
  let selectedLines: string[] = [];
  try {
    const rawSelected = await fs.readFile(selectedPath, 'utf-8');
    selectedLines = rawSelected.split('\n').filter((l) => l.trim().length > 0);
  } catch (err: any) {
    console.error(`[CLI Error] Could not read "${selectedPath}". Please run "npm run github:discover" first.`);
    process.exit(1);
  }

  const newRepoKeys: string[] = [];
  for (const line of selectedLines) {
    try {
      const item = JSON.parse(line);
      if (item.repository && typeof item.repository === 'string') {
        newRepoKeys.push(item.repository.trim());
      }
    } catch {
      continue;
    }
  }

  // 2. Read config/github.json
  let configData: any = { repos: [] };
  try {
    const rawConfig = await fs.readFile(configPath, 'utf-8');
    configData = JSON.parse(rawConfig);
    if (!Array.isArray(configData.repos)) {
      configData.repos = [];
    }
  } catch {
    configData = { repos: [] };
  }

  const existingSet = new Set(configData.repos.map((r: string) => r.toLowerCase().trim()));
  let addedCount = 0;

  for (const repo of newRepoKeys) {
    const lower = repo.toLowerCase();
    if (!existingSet.has(lower)) {
      existingSet.add(lower);
      configData.repos.push(repo);
      addedCount++;
    }
  }

  // 3. Save updated config/github.json
  await fs.writeFile(configPath, JSON.stringify(configData, null, 2), 'utf-8');

  console.log(`\n======================================================================`);
  console.log(`               ✅ GITHUB REPOSITORY APPEND COMPLETE                  `);
  console.log(`======================================================================`);
  console.log(`Selected Repositories Evaluated : ${newRepoKeys.length.toLocaleString()}`);
  console.log(`New Unique Repositories Added   : ${addedCount.toLocaleString()}`);
  console.log(`Total Repositories in Config    : ${configData.repos.length.toLocaleString()}`);
  console.log(`Config Updated                  : "${configPath}"`);
  console.log(`======================================================================\n`);
  console.log(`🚀 You can now run "npm run collect:github" to harvest all repositories!`);
}

main().catch((err) => {
  console.error('[CLI Error]', err);
  process.exit(1);
});
