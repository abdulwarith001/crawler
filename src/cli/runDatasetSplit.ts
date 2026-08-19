import '../utils/polyfill.js';
import { DatasetSplitter } from '../splitter/datasetSplitter.js';
import { SplitterConfigInput } from '../splitter/config/splitterConfig.js';

function parseArgs(args: string[]): SplitterConfigInput {
  const options: SplitterConfigInput = {};

  for (let i = 0; i < args.length; i++) {
    const arg = args[i];

    if ((arg === '--input' || arg === '--input-dir') && args[i + 1]) {
      options.inputDir = args[++i];
    } else if (arg === '--input-path' && args[i + 1]) {
      options.inputPath = args[++i];
    } else if (arg === '--output' && args[i + 1]) {
      options.outputDir = args[++i];
    } else if (arg === '--train-ratio' && args[i + 1]) {
      options.trainRatio = parseFloat(args[++i]);
    } else if (arg === '--validation-ratio' && args[i + 1]) {
      options.validationRatio = parseFloat(args[++i]);
    } else if (arg === '--test-ratio' && args[i + 1]) {
      options.testRatio = parseFloat(args[++i]);
    } else if (arg === '--seed' && args[i + 1]) {
      options.seed = parseInt(args[++i], 10);
    } else if (arg === '--shuffle') {
      options.shuffle = true;
    } else if (arg === '--no-shuffle' || arg === '--shuffle=false') {
      options.shuffle = false;
    }
  }

  return options;
}

async function main() {
  const args = process.argv.slice(2);
  const configInput = parseArgs(args);

  const splitter = new DatasetSplitter();
  await splitter.splitCorpus(configInput, (msg) => console.log(msg));
}

main().catch((err) => {
  console.error('[CLI Error]', err);
  process.exit(1);
});
