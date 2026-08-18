import '../utils/polyfill.js';
import fs from 'node:fs/promises';
import path from 'node:path';
import { SFTExporter } from '../sft/exporter.js';
import type { SFTExporterOptions } from '../sft/types.js';

async function loadEnvFile() {
  const envCandidates = [
    path.join(process.cwd(), '.env'),
    path.join(process.cwd(), 'config', 'keys.json'),
  ];
  for (const envPath of envCandidates) {
    try {
      const content = await fs.readFile(envPath, 'utf-8');
      if (envPath.endsWith('.json')) {
        const parsed = JSON.parse(content);
        if (parsed.STACK_EXCHANGE_KEY && !process.env.STACK_EXCHANGE_KEY) {
          process.env.STACK_EXCHANGE_KEY = parsed.STACK_EXCHANGE_KEY;
        }
      } else {
        for (const line of content.split('\n')) {
          const trimmed = line.trim();
          if (trimmed && !trimmed.startsWith('#') && trimmed.includes('=')) {
            const [k, ...v] = trimmed.split('=');
            if (k && !process.env[k.trim()]) {
              process.env[k.trim()] = v.join('=').trim().replace(/^["']|["']$/g, '');
            }
          }
        }
      }
    } catch {
      // Ignore missing env file
    }
  }
}

async function main() {
  await loadEnvFile();

  const options: SFTExporterOptions = {};

  const args = process.argv.slice(2);
  for (const arg of args) {
    if (arg.startsWith('--config=')) {
      options.configPath = arg.split('=')[1];
    } else if (arg.startsWith('--target=')) {
      options.targetExamples = parseInt(arg.split('=')[1], 10);
    } else if (arg.startsWith('--output=')) {
      options.preparedOutputPath = arg.split('=')[1];
    } else if (arg.startsWith('--seed=')) {
      options.seed = parseInt(arg.split('=')[1], 10);
    }
  }

  const exporter = new SFTExporter();
  const result = await exporter.exportDataset(options);

  console.log(`✅ SFT Dataset Export Completed Successfully! Total Samples: ${result.samples.length}`);
}

main().catch((err) => {
  console.error('❌ SFT Dataset Export Failed:', err.message || err);
  process.exit(1);
});
