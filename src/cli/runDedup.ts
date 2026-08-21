import '../utils/polyfill.js';
import { ParallelDedupOrchestrator } from '../dedup/parallelDedupOrchestrator.js';

async function main() {
  const flags = process.argv.slice(2).filter((arg) => arg.startsWith('--'));
  const positional = process.argv.slice(2).filter((arg) => !arg.startsWith('--'));

  const corpusInputPath = positional[0] || 'output/validated';
  const outputPath = positional[1] || 'output/deduplicated/deduplicated.jsonl';
  const reportPath = positional[2] || 'output/deduplicated/duplicates_removed.json';

  const orchestrator = new ParallelDedupOrchestrator({
    corpusInputPath,
    deduplicatedOutputPath: outputPath,
    reportOutputPath: reportPath,
    resume: flags.includes('--resume'),
  });

  await orchestrator.runDeduplication(corpusInputPath, outputPath, reportPath, (msg) => console.log(msg));
}

main().catch((err) => {
  console.error('[CLI Error]', err);
  process.exit(1);
});
