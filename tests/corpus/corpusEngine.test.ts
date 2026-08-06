import { describe, it, expect } from 'vitest';
import { CorpusEngine } from '../../src/corpus/engine/corpusEngine.js';
import { AdapterRegistry } from '../../src/corpus/adapters/adapterRegistry.js';
import { CorpusConfigLoader } from '../../src/corpus/config/corpusConfigLoader.js';
import { GitHubAdapter } from '../../src/corpus/adapters/githubAdapter.js';

describe('CorpusEngine Subsystem', () => {
  const configLoader = new CorpusConfigLoader();
  const config = configLoader.load();

  const registry = new AdapterRegistry();
  registry.registerAdapter(new GitHubAdapter());

  const engine = new CorpusEngine(registry, config);

  it('should transform raw validated records using matching adapter', () => {
    const rawRecords = [
      {
        id: 'gh-1',
        source: 'github',
        title: 'main.ts',
        repository: 'owner/repo',
        text: 'code text',
      },
    ];

    const result = engine.transformBatch(rawRecords, 'github');
    expect(result.convertedCount).toBe(1);
    expect(result.skippedCount).toBe(0);
    expect(result.documents[0].id).toBe('gh-1');
    expect(result.documents[0].plugin).toBe('github');
  });

  it('should skip malformed records without throwing an exception', () => {
    const rawRecords = [
      null,
      'invalid string record',
      { id: 'gh-valid', source: 'github', text: 'valid code text' },
    ];

    const logs: string[] = [];
    const result = engine.transformBatch(rawRecords, 'github', (msg) => logs.push(msg));

    expect(result.convertedCount).toBe(1);
    expect(result.skippedCount).toBe(2);
    expect(result.documents[0].id).toBe('gh-valid');
  });
});
