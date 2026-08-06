import { describe, expect, it } from 'vitest';
import { SplitterStream } from '../../src/splitter/storage/splitterStream.js';

describe('SplitterStream Storage Subsystem', () => {
  const streamHelper = new SplitterStream();

  it('should format TXT document with <|endofdoc|> delimiter', () => {
    const formatted = streamHelper.formatTXTDocument('Python is a programming language.');
    expect(formatted).toBe('Python is a programming language.\n\n<|endofdoc|>\n\n');
  });

  it('should trim text whitespace before adding delimiter', () => {
    const formatted = streamHelper.formatTXTDocument('   Hello World! \n  ');
    expect(formatted).toBe('Hello World!\n\n<|endofdoc|>\n\n');
  });
});
