/**
 * Minimalist CLI Argument Parser
 * Parses options like --input=<path>, -i <path>, --output=<path>, -o <path>, --plugin=<name>, -p <name>, --transformers=<list>, -t <list>, --seed=<url>, as well as positional args.
 */
export interface CliArgs {
  input?: string;
  inputs?: string[];
  output?: string;
  plugin?: string;
  transformers?: string;
  seed?: string;
  depth?: number;
  maxPages?: number;
  scopedPath?: boolean;
  adapter?: string;
  chunker?: string;
  model?: string;
  host?: string;
  dataset?: string;
  query?: string;
  topK?: number;
  domain?: string;
  tag?: string;
  author?: string;
  format?: string;
  positional: string[];
}

export function parseCliArgs(): CliArgs {
  const rawArgs = process.argv.slice(2);
  const result: CliArgs = { positional: [], inputs: [] };

  for (let i = 0; i < rawArgs.length; i++) {
    const arg = rawArgs[i];

    if (arg.startsWith('--input=')) {
      const val = arg.split('=')[1];
      result.input = val;
      result.inputs?.push(val);
    } else if (arg === '--input' || arg === '-i') {
      const val = rawArgs[++i];
      result.input = val;
      result.inputs?.push(val);
    } else if (arg.startsWith('--dataset=')) {

      result.dataset = arg.split('=')[1];
    } else if (arg === '--dataset' || arg === '-ds') {
      result.dataset = rawArgs[++i];
    } else if (arg.startsWith('--query=')) {
      result.query = arg.split('=')[1];
    } else if (arg === '--query' || arg === '-q') {
      result.query = rawArgs[++i];
    } else if (arg.startsWith('--top=') || arg.startsWith('--topK=')) {
      result.topK = parseInt(arg.split('=')[1], 10);
    } else if (arg === '--top' || arg === '--topK' || arg === '-k') {
      result.topK = parseInt(rawArgs[++i], 10);
    } else if (arg.startsWith('--domain=')) {
      result.domain = arg.split('=')[1];
    } else if (arg === '--domain') {
      result.domain = rawArgs[++i];
    } else if (arg.startsWith('--tag=') || arg.startsWith('--tags=')) {
      result.tag = arg.split('=')[1];
    } else if (arg === '--tag' || arg === '--tags') {
      result.tag = rawArgs[++i];
    } else if (arg.startsWith('--author=')) {
      result.author = arg.split('=')[1];
    } else if (arg === '--author') {
      result.author = rawArgs[++i];
    } else if (arg.startsWith('--format=')) {
      result.format = arg.split('=')[1];
    } else if (arg === '--format' || arg === '-fmt') {
      result.format = rawArgs[++i];
    } else if (arg.startsWith('--output=')) {
      result.output = arg.split('=')[1];
    } else if (arg === '--output' || arg === '-o') {
      result.output = rawArgs[++i];
    } else if (arg.startsWith('--plugin=')) {
      result.plugin = arg.split('=')[1];
    } else if (arg === '--plugin' || arg === '-p') {
      result.plugin = rawArgs[++i];
    } else if (arg.startsWith('--transformers=')) {
      result.transformers = arg.split('=')[1];
    } else if (arg === '--transformers' || arg === '-t') {
      result.transformers = rawArgs[++i];
    } else if (arg.startsWith('--adapter=')) {
      result.adapter = arg.split('=')[1];
    } else if (arg === '--adapter' || arg === '-a') {
      result.adapter = rawArgs[++i];
    } else if (arg.startsWith('--chunker=')) {
      result.chunker = arg.split('=')[1];
    } else if (arg === '--chunker' || arg === '-c') {
      result.chunker = rawArgs[++i];
    } else if (arg.startsWith('--model=')) {
      result.model = arg.split('=')[1];
    } else if (arg === '--model' || arg === '-mod') {
      result.model = rawArgs[++i];
    } else if (arg.startsWith('--host=')) {
      result.host = arg.split('=')[1];
    } else if (arg === '--host') {
      result.host = rawArgs[++i];
    } else if (arg.startsWith('--seed=')) {
      result.seed = arg.split('=')[1];
    } else if (arg === '--seed' || arg === '-s') {
      result.seed = rawArgs[++i];
    } else if (arg.startsWith('--depth=')) {
      result.depth = parseInt(arg.split('=')[1], 10);
    } else if (arg === '--depth' || arg === '-d') {
      result.depth = parseInt(rawArgs[++i], 10);
    } else if (arg.startsWith('--maxPages=')) {
      result.maxPages = parseInt(arg.split('=')[1], 10);
    } else if (arg === '--maxPages' || arg === '-m') {
      result.maxPages = parseInt(rawArgs[++i], 10);
    } else if (arg === '--scopedPath' || arg === '-sp') {
      result.scopedPath = true;
    } else if (!arg.startsWith('-')) {
      result.positional.push(arg);
    }
  }

  return result;
}
