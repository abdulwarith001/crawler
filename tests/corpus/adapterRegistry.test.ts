import { describe, it, expect } from 'vitest';
import { AdapterRegistry } from '../../src/corpus/adapters/adapterRegistry.js';
import { CorpusAdapter } from '../../src/corpus/adapters/adapterInterface.js';
import { CorpusDocument } from '../../src/corpus/types/index.js';

describe('AdapterRegistry Subsystem', () => {
  const mockGitHubAdapter: CorpusAdapter = {
    plugin: 'github',
    supports: (record: any) => record?.source === 'github' || record?.plugin === 'github',
    transform: (record: any): CorpusDocument => ({
      id: record.id,
      source: 'github',
      plugin: 'github',
      text: record.text,
      metadata: {},
    }),
  };

  const mockDocsAdapter: CorpusAdapter = {
    plugin: 'documentation',
    supports: (record: any) => record?.source === 'documentation' || record?.source === 'doc',
    transform: (record: any): CorpusDocument => ({
      id: record.id,
      source: 'documentation',
      plugin: 'documentation',
      text: record.text,
      metadata: {},
    }),
  };

  it('should register and select matching adapter based on record payload', () => {
    const registry = new AdapterRegistry();
    registry.registerAdapter(mockGitHubAdapter);
    registry.registerAdapter(mockDocsAdapter);

    const ghRecord = { id: '1', source: 'github', text: 'code' };
    const docRecord = { id: '2', source: 'documentation', text: 'docs' };

    const selectedGh = registry.selectAdapter(ghRecord);
    expect(selectedGh?.plugin).toBe('github');

    const selectedDoc = registry.selectAdapter(docRecord);
    expect(selectedDoc?.plugin).toBe('documentation');
  });

  it('should return null if no registered adapter supports record', () => {
    const registry = new AdapterRegistry();
    registry.registerAdapter(mockGitHubAdapter);

    const unknownRecord = { id: '3', source: 'unknown', text: 'test' };
    expect(registry.selectAdapter(unknownRecord)).toBeNull();
  });
});
