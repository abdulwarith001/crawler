import '../utils/polyfill.js';
import { Validator } from '../validator/validator.js';

async function main() {
  const args = process.argv.slice(2);
  const transformedDir = args[0] || 'output/transformed';
  const reportPath = args[1] || 'output/validated/validation-report.json';

  const validator = new Validator({
    reportOutputPath: reportPath,
  });

  await validator.validateTransformedDatasets(transformedDir, (msg: string) => console.log(msg));
}

main().catch((err) => {
  console.error('[CLI Error]', err);
  process.exit(1);
});
