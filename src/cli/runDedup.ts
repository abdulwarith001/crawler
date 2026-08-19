import '../utils/polyfill.js';
import { ParallelDedupOrchestrator } from '../dedup/parallelDedupOrchestrator.js';

async function main() {
  const args = process.argv.slice(2);
  const corpusInputPath = args[0] || 'output/validated';
  const outputPath = args[1] || 'output/deduplicated/deduplicated.jsonl';
  const reportPath = args[2] || 'output/deduplicated/duplicates_removed.json';

  const orchestrator = new ParallelDedupOrchestrator({
    corpusInputPath,
    deduplicatedOutputPath: outputPath,
    reportOutputPath: reportPath,
  });

  await orchestrator.runDeduplication(corpusInputPath, outputPath, reportPath, (msg) => console.log(msg));
}

main().catch((err) => {
  console.error('[CLI Error]', err);
  process.exit(1);
});
