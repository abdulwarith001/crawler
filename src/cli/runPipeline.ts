import { execSync } from 'node:child_process';

interface Step {
  name: string;
  cmd: string;
  skipFlag: string;
}

const steps: Step[] = [
  // 1. Collectors
  { name: 'Collect GitHub', cmd: 'npx tsx src/cli/runGitHubCollect.ts', skipFlag: '--skip-collect' },
  { name: 'Collect Docs', cmd: 'npx tsx src/cli/runDocCollect.ts', skipFlag: '--skip-collect' },
  { name: 'Collect StackOverflow', cmd: 'npx tsx src/cli/runStackCollect.ts', skipFlag: '--skip-collect' },
  { name: 'Collect Wikipedia', cmd: 'npx tsx src/cli/runWikiCollect.ts', skipFlag: '--skip-collect' },

  // 2. Extractors
  { name: 'Extract GitHub', cmd: 'npx tsx src/cli/runGitHubExtract.ts', skipFlag: '--skip-extract' },
  { name: 'Extract Docs', cmd: 'npx tsx src/cli/runDocExtract.ts', skipFlag: '--skip-extract' },
  { name: 'Extract StackOverflow', cmd: 'npx tsx src/cli/runStackExtract.ts', skipFlag: '--skip-extract' },
  { name: 'Extract Wikipedia', cmd: 'npx tsx src/cli/runWikiExtract.ts', skipFlag: '--skip-extract' },

  // 3. Transformers
  { name: 'Transform GitHub', cmd: 'npx tsx src/cli/runGitHubTransform.ts', skipFlag: '--skip-transform' },
  { name: 'Transform Docs', cmd: 'npx tsx src/cli/runDocTransform.ts', skipFlag: '--skip-transform' },
  { name: 'Transform StackOverflow', cmd: 'npx tsx src/cli/runStackTransform.ts', skipFlag: '--skip-transform' },
  { name: 'Transform Wikipedia', cmd: 'npx tsx src/cli/runWikiTransform.ts', skipFlag: '--skip-transform' },

  // 4. Validator
  { name: 'Validate Transformed Datasets', cmd: 'npx tsx src/cli/runValidate.ts', skipFlag: '--skip-validate' },

  // 5. Deduplication Engine
  { name: 'Deduplication Engine', cmd: 'npx tsx src/cli/runDedup.ts', skipFlag: '--skip-dedup' },

  // 6. Corpus Builder
  { name: 'Build Official Release Corpus', cmd: 'npx tsx src/cli/runCorpusBuild.ts', skipFlag: '--skip-corpus' },

  // 7. Dataset Splitter
  { name: 'Split Datasets', cmd: 'npx tsx src/cli/runDatasetSplit.ts', skipFlag: '--skip-split' },
];

async function main() {
  const args = process.argv.slice(2);
  const startTime = Date.now();

  console.log(`\n=========================================================`);
  console.log(`🚀 RUNNING FULL AI DATA PREPARATION PIPELINE`);
  console.log(`=========================================================\n`);

  for (const step of steps) {
    const isSkipped = args.includes(step.skipFlag);
    if (isSkipped) {
      console.log(`⏭ Skipping ${step.name} (${step.skipFlag})\n`);
      continue;
    }

    console.log(`---------------------------------------------------------`);
    console.log(`▶ Executing Command: ${step.name}`);
    console.log(`  $ ${step.cmd}`);
    console.log(`---------------------------------------------------------`);

    try {
      execSync(step.cmd, { stdio: 'inherit', cwd: process.cwd() });
      console.log(`✔ Completed ${step.name}\n`);
    } catch (err: any) {
      console.warn(`⚠️ Warning: ${step.name} command finished with non-zero code or missing input data.\n`);
    }
  }

  const durationSec = ((Date.now() - startTime) / 1000).toFixed(2);
  console.log(`=========================================================`);
  console.log(`🎉 PIPELINE COMPLETED IN ${durationSec}s`);
  console.log(`=========================================================\n`);
}

main().catch((err) => {
  console.error('[Pipeline CLI Error]', err);
  process.exit(1);
});
