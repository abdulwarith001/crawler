import { TokenizerPreparationConfigLoader } from '../tokenizer/config/tokenizerPreparationConfigLoader.js';
import { TokenizerPreparer } from '../tokenizer/tokenizerPreparer.js';

async function main() {
  const args = process.argv.slice(2);
  let configPath = 'config/json/tokenizer_preparation.json';

  // Parse optional CLI overrides
  let targetTokensOverride: number | undefined;
  let inputDirOverride: string | undefined;
  let outputDirOverride: string | undefined;
  let seedOverride: number | undefined;

  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--config' && args[i + 1]) {
      configPath = args[++i];
    } else if (args[i] === '--target-tokens' && args[i + 1]) {
      targetTokensOverride = parseInt(args[++i], 10);
    } else if (args[i] === '--input-dir' && args[i + 1]) {
      inputDirOverride = args[++i];
    } else if (args[i] === '--output-dir' && args[i + 1]) {
      outputDirOverride = args[++i];
    } else if (args[i] === '--seed' && args[i + 1]) {
      seedOverride = parseInt(args[++i], 10);
    }
  }

  const config = await TokenizerPreparationConfigLoader.load(configPath);

  if (targetTokensOverride !== undefined) config.targetTokens = targetTokensOverride;
  if (inputDirOverride !== undefined) config.inputDir = inputDirOverride;
  if (outputDirOverride !== undefined) config.outputDir = outputDirOverride;
  if (seedOverride !== undefined) config.seed = seedOverride;

  const preparer = new TokenizerPreparer(config);
  await preparer.prepare();
}

main().catch((err) => {
  console.error('❌ Tokenizer preparation failed:', err);
  process.exit(1);
});
