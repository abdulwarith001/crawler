import { parseCliArgs } from './args.js';
import { VectorSearchEngine } from '../engine/vectorSearchEngine.js';
import { OllamaEmbeddingProvider } from '../providers/ollamaEmbeddingProvider.js';
import { CliFormatter } from '../formatters/cliFormatter.js';
import { JsonFormatter } from '../formatters/jsonFormatter.js';

/**
 * CLI Search Runner for Vector Search Engine
 *
 * Usage:
 * npm run search -- --dataset output/articles.embeddings.json --query "How does useEffect work?" --top 5 --domain developer.mozilla.org --tag proxy
 */
export async function runSearch(): Promise<void> {
  const args = parseCliArgs();

  const datasetPath = args.dataset || args.input;
  const queryText = args.query || args.positional[0];
  const topK = args.topK || 5;
  const modelName = args.model || 'nomic-embed-text';
  const hostUrl = args.host || 'http://127.0.0.1:11434';
  const formatType = (args.format || 'json').toLowerCase();

  if (!datasetPath) {
    console.error('❌ Error: Missing required --dataset argument.');
    console.log('\nExample Usage:');
    console.log(
      '  npm run search -- --dataset output/articles.embeddings.json --query "How does useEffect work?" --top 5\n'
    );
    process.exit(1);
  }

  if (!queryText) {
    console.error('❌ Error: Missing search query. Please specify --query "your question"');
    console.log('\nExample Usage:');
    console.log(
      '  npm run search -- --dataset output/articles.embeddings.json --query "How does useEffect work?" --top 5\n'
    );
    process.exit(1);
  }

  // Construct dynamic metadata filter criteria from CLI flags
  const filterCriteria: Record<string, unknown> = {};
  if (args.domain) filterCriteria.domain = args.domain;
  if (args.tag) filterCriteria.tags = args.tag;
  if (args.author) filterCriteria.author = args.author;

  const provider = new OllamaEmbeddingProvider({
    model: modelName,
    host: hostUrl,
  });

  const searchEngine = new VectorSearchEngine();

  try {
    const { results, stats, metrics } = await searchEngine.search({
      dataset: datasetPath,
      query: queryText,
      topK,
      provider,
      filter: Object.keys(filterCriteria).length > 0 ? filterCriteria : undefined,
    });

    console.log('==================================================');
    console.log('🎯 SEARCH RESULTS (TOP MATCHES)');
    console.log('==================================================');

    // Select Formatter (CLI text blocks or JSON)
    const formatter = formatType === 'cli' ? new CliFormatter() : new JsonFormatter();
    console.log(formatter.format(results, stats));

    console.log('\n✅ Search completed successfully.');
  } catch (err: any) {
    console.error(`❌ Vector search failed: ${err.message}`);
    process.exit(1);
  }
}

// Execute CLI runner if directly called
if (import.meta.url === `file://${process.argv[1]}`) {
  runSearch();
}
