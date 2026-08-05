import * as fs from 'node:fs';
import * as readline from 'node:readline';
import * as path from 'node:path';

/**
 * Converts a large disk-streamed .jsonl (or .tmp.jsonl) crawler output file
 * into a standard formatted JSON array file ([...]) using zero-memory streaming.
 *
 * Usage:
 * npx tsx src/cli/runConvertJsonl.ts <input-file.jsonl> [output-file.json]
 */
async function convertJsonlToJson() {
  const args = process.argv.slice(2);
  const inputFile = args[0];

  if (!inputFile) {
    console.error('❌ Please specify an input .jsonl file path.');
    console.log('Example: npx tsx src/cli/runConvertJsonl.ts output/crawl_2026-08-04T20-07-14.json.tmp.jsonl output/dev-to-crawl.json');
    process.exit(1);
  }

  const resolvedInputPath = path.resolve(process.cwd(), inputFile);
  if (!fs.existsSync(resolvedInputPath)) {
    console.error(`❌ Input file not found: ${resolvedInputPath}`);
    process.exit(1);
  }

  let outputFile = args[1];
  if (!outputFile) {
    // Default output path: strip .tmp.jsonl / .jsonl and replace with .json
    outputFile = inputFile.replace(/\.tmp\.jsonl$/, '.json').replace(/\.jsonl$/, '.json');
    if (outputFile === inputFile) {
      outputFile = inputFile + '.json';
    }
  }
  const resolvedOutputPath = path.resolve(process.cwd(), outputFile);

  console.log('==================================================');
  console.log('🔄 CONVERTING JSONL TO STANDARD JSON ARRAY');
  console.log(`Input:  ${resolvedInputPath}`);
  console.log(`Output: ${resolvedOutputPath}`);
  console.log('==================================================\n');

  const fileStream = fs.createReadStream(resolvedInputPath, { encoding: 'utf-8' });
  const rl = readline.createInterface({
    input: fileStream,
    crlfDelay: Infinity,
  });

  const writeStream = fs.createWriteStream(resolvedOutputPath, { encoding: 'utf-8' });

  writeStream.write('[\n');

  let lineCount = 0;
  let isFirstLine = true;

  for await (const line of rl) {
    const trimmed = line.trim();
    if (!trimmed) continue;

    if (!isFirstLine) {
      writeStream.write(',\n');
    } else {
      isFirstLine = false;
    }

    writeStream.write(trimmed);
    lineCount++;

    if (lineCount % 1000 === 0) {
      process.stdout.write(`\rProcessed ${lineCount} pages...`);
    }
  }

  writeStream.write('\n]\n');

  await new Promise<void>((resolve) => {
    writeStream.end(() => resolve());
  });

  console.log(`\n\n✅ Successfully converted ${lineCount} pages to standard JSON array!`);
  console.log(`File saved to: ${resolvedOutputPath}`);
}

convertJsonlToJson().catch((err) => {
  console.error('\n❌ Conversion failed:', err);
  process.exit(1);
});
