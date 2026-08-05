import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import { parseCliArgs } from '../src/cli/args.js';

describe('CLI Argument Parser (parseCliArgs)', () => {
  let originalArgv: string[];

  beforeEach(() => {
    originalArgv = process.argv;
  });

  afterEach(() => {
    process.argv = originalArgv;
  });

  it('should parse positional input and output arguments', () => {
    process.argv = ['node', 'script.js', 'custom_crawl.json', 'custom_out.json'];
    const args = parseCliArgs();

    expect(args.positional).toEqual(['custom_crawl.json', 'custom_out.json']);
  });

  it('should parse --input= and --output= flags', () => {
    process.argv = ['node', 'script.js', '--input=crawl.json', '--output=generators.json'];
    const args = parseCliArgs();

    expect(args.input).toBe('crawl.json');
    expect(args.output).toBe('generators.json');
  });

  it('should parse --plugin= and -p flags', () => {
    process.argv = ['node', 'script.js', '--plugin=article'];
    const args1 = parseCliArgs();
    expect(args1.plugin).toBe('article');

    process.argv = ['node', 'script.js', '-p', 'book'];
    const args2 = parseCliArgs();
    expect(args2.plugin).toBe('book');
  });

  it('should parse --transformers= and -t flags', () => {
    process.argv = ['node', 'script.js', '--transformers=date,slug'];
    const args1 = parseCliArgs();
    expect(args1.transformers).toBe('date,slug');

    process.argv = ['node', 'script.js', '-t', 'brand,power'];
    const args2 = parseCliArgs();
    expect(args2.transformers).toBe('brand,power');
  });



  it('should parse -i and -o short flags', () => {
    process.argv = ['node', 'script.js', '-i', 'in.json', '-o', 'out.json'];
    const args = parseCliArgs();

    expect(args.input).toBe('in.json');
    expect(args.output).toBe('out.json');
  });

  it('should parse embedding engine options --adapter, --chunker, --model, --host', () => {
    process.argv = ['node', 'script.js', '-a', 'article', '-c', 'paragraph', '--model=nomic-embed-text', '--host=http://localhost:11434'];
    const args = parseCliArgs();

    expect(args.adapter).toBe('article');
    expect(args.chunker).toBe('paragraph');
    expect(args.model).toBe('nomic-embed-text');
    expect(args.host).toBe('http://localhost:11434');
  });

  it('should parse crawler options --seed, --depth, --maxPages', () => {
    process.argv = ['node', 'script.js', '--seed=https://example.com', '--depth=3', '--maxPages=50'];
    const args = parseCliArgs();

    expect(args.seed).toBe('https://example.com');
    expect(args.depth).toBe(3);
    expect(args.maxPages).toBe(50);
  });
});
