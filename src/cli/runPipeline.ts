import '../utils/polyfill.js';
import { execSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';

interface Step {
  name: string;
  cmd: string;
  skipFlag: string;
  customSkipFlag?: string;
}

const STATUS_LOG_PATH = path.join(process.cwd(), 'pipeline_status.log');
const LOGS_DIR = path.join(process.cwd(), 'logs');
const GENERAL_LOG_PATH = path.join(LOGS_DIR, 'logs');
const ERROR_LOG_PATH = path.join(LOGS_DIR, 'error');

const steps: Step[] = [
  // 1. Collectors
  { name: 'Collect GitHub', cmd: 'npx tsx src/cli/runGitHubCollect.ts', skipFlag: '--skip-collect', customSkipFlag: '--skip-github-collect' },
  { name: 'Collect Docs', cmd: 'npx tsx src/cli/runDocCollect.ts', skipFlag: '--skip-collect', customSkipFlag: '--skip-doc-collect' },
  { name: 'Collect StackOverflow', cmd: 'npx tsx src/cli/runStackCollect.ts', skipFlag: '--skip-collect', customSkipFlag: '--skip-stack-collect' },
  { name: 'Collect Wikipedia', cmd: 'npx tsx src/cli/runWikiCollect.ts', skipFlag: '--skip-collect', customSkipFlag: '--skip-wiki-collect' },
  { name: 'Collect Books', cmd: 'npx tsx src/cli/runBooksCollect.ts', skipFlag: '--skip-collect', customSkipFlag: '--skip-books-collect' },

  // 2. Extractors
  { name: 'Extract GitHub', cmd: 'npx tsx src/cli/runGitHubExtract.ts', skipFlag: '--skip-extract' },
  { name: 'Extract Docs', cmd: 'npx tsx src/cli/runDocExtract.ts', skipFlag: '--skip-extract' },
  { name: 'Extract StackOverflow', cmd: 'npx tsx src/cli/runStackExtract.ts', skipFlag: '--skip-extract' },
  { name: 'Extract Wikipedia', cmd: 'npx tsx src/cli/runWikiExtract.ts', skipFlag: '--skip-extract' },
  { name: 'Extract Books', cmd: 'npx tsx src/cli/runBooksExtract.ts', skipFlag: '--skip-extract' },

  // 3. Transformers
  { name: 'Transform GitHub', cmd: 'npx tsx src/cli/runGitHubTransform.ts', skipFlag: '--skip-transform' },
  { name: 'Transform Docs', cmd: 'npx tsx src/cli/runDocTransform.ts', skipFlag: '--skip-transform' },
  { name: 'Transform StackOverflow', cmd: 'npx tsx src/cli/runStackTransform.ts', skipFlag: '--skip-transform' },
  { name: 'Transform Wikipedia', cmd: 'npx tsx src/cli/runWikiTransform.ts', skipFlag: '--skip-transform' },
  { name: 'Transform Books', cmd: 'npx tsx src/cli/runBooksTransform.ts', skipFlag: '--skip-transform' },

  // 4. Validator
  { name: 'Validate Transformed Datasets', cmd: 'npx tsx src/cli/runValidate.ts', skipFlag: '--skip-validate' },

  // 5. Deduplication Engine
  { name: 'Deduplication Engine', cmd: 'npx tsx src/cli/runDedup.ts', skipFlag: '--skip-dedup' },

  // 6. Corpus Builder
  { name: 'Build Official Release Corpus', cmd: 'npx tsx src/cli/runCorpusBuild.ts', skipFlag: '--skip-corpus' },

  // 7. Dataset Splitter
  { name: 'Split Datasets', cmd: 'npx tsx src/cli/runDatasetSplit.ts', skipFlag: '--skip-split' },
];

function ensureLogsDir() {
  if (!fs.existsSync(LOGS_DIR)) {
    fs.mkdirSync(LOGS_DIR, { recursive: true });
  }
}

function appendGeneralLog(message: string) {
  ensureLogsDir();
  const timestamp = new Date().toISOString();
  fs.appendFileSync(GENERAL_LOG_PATH, `[${timestamp}] ${message}\n`, 'utf-8');
}

function appendErrorLog(stageName: string, errorDetails: string) {
  ensureLogsDir();
  const timestamp = new Date().toISOString();
  const entry = [
    `[${timestamp}] STAGE ERROR: ${stageName}`,
    `---------------------------------------------------------`,
    errorDetails,
    `---------------------------------------------------------`,
    '',
  ].join('\n');
  fs.appendFileSync(ERROR_LOG_PATH, entry + '\n', 'utf-8');
}

function updateStatusLog(
  stageName: string,
  stageIndex: number,
  totalStages: number,
  status: 'IN_PROGRESS' | 'COMPLETED' | 'SKIPPED' | 'WARNING' | 'FAILED' | 'PIPELINE_COMPLETE',
  resultSummary: string
) {
  const timestamp = new Date().toISOString();
  const logContent = [
    `[${timestamp}] PIPELINE STATUS`,
    `---------------------------------------------------------`,
    `Current Stage : [${stageIndex}/${totalStages}] ${stageName}`,
    `Status        : ${status}`,
    `Result Summary: ${resultSummary}`,
    `---------------------------------------------------------`,
    `Last Updated  : ${timestamp}`,
  ].join('\n');

  try {
    fs.writeFileSync(STATUS_LOG_PATH, logContent + '\n', 'utf-8');
  } catch (err) {
    console.error('Failed to write status log:', err);
  }

  appendGeneralLog(`Stage: [${stageIndex}/${totalStages}] ${stageName} | Status: ${status} | Summary: ${resultSummary}`);
}

async function main() {
  const args = process.argv.slice(2);
  const startTime = Date.now();
  const totalSteps = steps.length;

  console.log(`\n=========================================================`);
  console.log(`🚀 RUNNING FULL AI DATA PREPARATION PIPELINE`);
  console.log(`=========================================================\n`);

  appendGeneralLog('=== STARTING NEW PIPELINE RUN ===');
  updateStatusLog(
    'Pipeline Initialization',
    0,
    totalSteps,
    'IN_PROGRESS',
    'Pipeline started.'
  );

  let stepIdx = 0;
  for (const step of steps) {
    stepIdx++;
    const isSkipped = args.includes(step.skipFlag) || (step.customSkipFlag && args.includes(step.customSkipFlag));
    if (isSkipped) {
      console.log(`⏭ Skipping ${step.name} (${step.skipFlag})\n`);
      updateStatusLog(
        step.name,
        stepIdx,
        totalSteps,
        'SKIPPED',
        `Skipped stage via ${step.skipFlag} flag.`
      );
      continue;
    }

    console.log(`---------------------------------------------------------`);
    console.log(`▶ Executing Command: ${step.name}`);
    console.log(`  $ ${step.cmd}`);
    console.log(`---------------------------------------------------------`);

    updateStatusLog(
      step.name,
      stepIdx,
      totalSteps,
      'IN_PROGRESS',
      `Executing command: ${step.cmd}`
    );

    const stepStart = Date.now();
    try {
      const output = execSync(step.cmd, { stdio: 'pipe', cwd: process.cwd() });
      if (output) process.stdout.write(output);
      const elapsed = ((Date.now() - stepStart) / 1000).toFixed(2);
      console.log(`✔ Completed ${step.name}\n`);
      updateStatusLog(
        step.name,
        stepIdx,
        totalSteps,
        'COMPLETED',
        `Successfully completed in ${elapsed}s.`
      );
    } catch (err: any) {
      if (err.stdout) process.stdout.write(err.stdout);
      if (err.stderr) process.stderr.write(err.stderr);

      const stderrOutput = err.stderr ? err.stderr.toString() : '';
      const stdoutOutput = err.stdout ? err.stdout.toString() : '';
      const fullErrorDetail = [
        `Command       : ${step.cmd}`,
        `Exit Status   : ${err.status ?? 'Unknown'}`,
        `Error Message : ${err.message}`,
        stderrOutput ? `\n[STDERR Output]:\n${stderrOutput}` : '',
        stdoutOutput ? `\n[STDOUT Output Tail]:\n${stdoutOutput.slice(-2000)}` : '',
      ].filter(Boolean).join('\n');

      console.warn(`⚠️ Warning: ${step.name} command finished with non-zero code or missing input data.\n`);
      appendErrorLog(step.name, fullErrorDetail);
      updateStatusLog(
        step.name,
        stepIdx,
        totalSteps,
        'WARNING',
        `Command completed with warning or error: ${err.message || 'Check logs/error'}`
      );
    }
  }

  const durationSec = ((Date.now() - startTime) / 1000).toFixed(2);
  console.log(`=========================================================`);
  console.log(`🎉 PIPELINE COMPLETED IN ${durationSec}s`);
  console.log(`=========================================================\n`);

  appendGeneralLog(`=== PIPELINE FINISHED IN ${durationSec}s ===`);
  updateStatusLog(
    'Full Pipeline',
    totalSteps,
    totalSteps,
    'PIPELINE_COMPLETE',
    `All pipeline stages finished in ${durationSec}s.`
  );
}

main().catch((err) => {
  const errorMsg = err.stack || err.message || String(err);
  appendErrorLog('Pipeline Orchestrator', errorMsg);
  updateStatusLog(
    'Pipeline Error',
    0,
    steps.length,
    'FAILED',
    `Uncaught pipeline error: ${err.message || String(err)}`
  );
  console.error('[Pipeline CLI Error]', err);
  process.exit(1);
});
