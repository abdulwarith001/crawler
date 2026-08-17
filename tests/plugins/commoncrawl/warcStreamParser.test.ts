import { describe, it, expect } from 'vitest';
import { WarcStreamParser } from '../../../src/plugins/commoncrawl/parser/warcStreamParser.js';

describe('WarcStreamParser', () => {
  it('correctly parses WARC/1.0 conversion records from an async line stream', async () => {
    async function* mockWarcStream() {
      const lines = [
        'WARC/1.0',
        'WARC-Type: warcinfo',
        'Content-Length: 100',
        '',
        'Some info payload',
        '',
        'WARC/1.0',
        'WARC-Type: conversion',
        'WARC-Target-URI: https://stanford.edu/cs224n/lecture1.html',
        'WARC-Date: 2024-12-15T08:20:00Z',
        'WARC-Record-ID: <urn:uuid:12345>',
        'Content-Type: text/plain',
        'Content-Length: 250',
        '',
        'Natural Language Processing with Deep Learning.',
        'Word vectors and semantic embeddings are core components.',
        '',
        'WARC/1.0',
        'WARC-Type: conversion',
        'WARC-Target-URI: https://arxiv.org/abs/1706.03762',
        'WARC-Date: 2024-12-15T08:25:00Z',
        'Content-Length: 180',
        '',
        'Attention Is All You Need.',
        'The dominant sequence transduction models are based on complex recurrent or convolutional neural networks.',
      ];

      for (const line of lines) {
        yield line;
      }
    }

    const records = [];
    for await (const record of WarcStreamParser.parseRecords(mockWarcStream())) {
      records.push(record);
    }

    expect(records.length).toBe(2);
    expect(records[0].targetUri).toBe('https://stanford.edu/cs224n/lecture1.html');
    expect(records[0].payload).toContain('Word vectors and semantic embeddings');
    expect(records[1].targetUri).toBe('https://arxiv.org/abs/1706.03762');
    expect(records[1].payload).toContain('Attention Is All You Need');
  });
});
