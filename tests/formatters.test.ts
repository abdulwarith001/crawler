import { describe, it, expect } from 'vitest';
import { CliFormatter } from '../src/formatters/cliFormatter.js';
import { JsonFormatter } from '../src/formatters/jsonFormatter.js';
import { SearchResult } from '../src/types/search.js';

describe('Search Result Formatters', () => {
  const sampleResults: SearchResult[] = [
    {
      id: 'proxy-doc-1',
      score: 0.744,
      text: 'The Proxy constructor creates Proxy objects that wrap another object...',
      metadata: {
        title: 'Proxy() constructor',
        tags: ['JavaScript', 'Proxy', 'Reference'],
        url: 'https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Proxy/Proxy',
      },
    },
  ];

  it('CliFormatter should render human-readable terminal blocks', () => {
    const cliFormatter = new CliFormatter();
    const output = cliFormatter.format(sampleResults);

    expect(output).toContain('1. Proxy() constructor');
    expect(output).toContain('Score: 0.744');
    expect(output).toContain('The Proxy constructor creates Proxy objects');
    expect(output).toContain('JavaScript, Proxy, Reference');
    expect(output).toContain('https://developer.mozilla.org/');
  });

  it('JsonFormatter should render valid pretty-printed JSON string', () => {
    const jsonFormatter = new JsonFormatter();
    const output = jsonFormatter.format(sampleResults);

    const parsed = JSON.parse(output);
    expect(Array.isArray(parsed)).toBe(true);
    expect(parsed[0].score).toBe(0.744);
    expect(parsed[0].metadata.title).toBe('Proxy() constructor');
  });
});
