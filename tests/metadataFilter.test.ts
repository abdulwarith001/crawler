import { describe, it, expect } from 'vitest';
import { SimpleMetadataFilter } from '../src/filters/simpleMetadataFilter.js';
import { VectorItem } from '../src/types/search.js';

describe('SimpleMetadataFilter', () => {
  const filter = new SimpleMetadataFilter();

  const item: VectorItem = {
    id: 'doc-1',
    text: 'Understanding useEffect',
    embedding: [0.1, 0.2],
    metadata: {
      title: 'React Hooks',
      tags: ['react', 'javascript', 'frontend'],
      domain: 'react.dev',
    },
  };

  it('should return true when no filter criteria are provided', () => {
    expect(filter.filter(item, undefined)).toBe(true);
    expect(filter.filter(item, {})).toBe(true);
  });

  it('should match exact metadata properties', () => {
    expect(filter.filter(item, { domain: 'react.dev' })).toBe(true);
    expect(filter.filter(item, { domain: 'developer.mozilla.org' })).toBe(false);
  });

  it('should match tags within array metadata', () => {
    expect(filter.filter(item, { tags: 'react' })).toBe(true);
    expect(filter.filter(item, { tags: ['javascript'] })).toBe(true);
    expect(filter.filter(item, { tags: ['python'] })).toBe(false);
  });
});
