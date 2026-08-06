import { describe, it, expect } from 'vitest';
import { RepositoryInputParser, InvalidRepositoryInputError } from '../../src/plugins/github/models/repositoryInput.js';

describe('RepositoryInputParser', () => {
  const parser = new RepositoryInputParser();

  it('should parse standard "owner/repo" strings', () => {
    const input = ['facebook/react', 'microsoft/vscode'];
    const result = parser.parse(input);

    expect(result).toEqual([
      { owner: 'facebook', repo: 'react' },
      { owner: 'microsoft', repo: 'vscode' },
    ]);
  });

  it('should parse GitHub URLs and strip .git extensions', () => {
    const input = [
      'https://github.com/facebook/react.git',
      'http://github.com/nodejs/node',
    ];
    const result = parser.parse(input);

    expect(result).toEqual([
      { owner: 'facebook', repo: 'react' },
      { owner: 'nodejs', repo: 'node' },
    ]);
  });

  it('should parse object input formats', () => {
    const input = [
      { owner: 'facebook', repo: 'react' },
      { organization: 'microsoft', name: 'vscode' },
    ];
    const result = parser.parse(input);

    expect(result).toEqual([
      { owner: 'facebook', repo: 'react' },
      { owner: 'microsoft', repo: 'vscode' },
    ]);
  });

  it('should parse JSON string inputs', () => {
    const jsonString = JSON.stringify([
      'facebook/react',
      { owner: 'torvalds', repo: 'linux' },
    ]);
    const result = parser.parse(jsonString);

    expect(result).toEqual([
      { owner: 'facebook', repo: 'react' },
      { owner: 'torvalds', repo: 'linux' },
    ]);
  });

  it('should deduplicate identical repositories case-insensitively', () => {
    const input = [
      'facebook/react',
      'FACEBOOK/REACT',
      { owner: 'facebook', repo: 'react' },
    ];
    const result = parser.parse(input);

    expect(result).toHaveLength(1);
    expect(result[0]).toEqual({ owner: 'facebook', repo: 'react' });
  });

  it('should throw InvalidRepositoryInputError for invalid string formats', () => {
    expect(() => parser.parse(['invalid-format-without-slash'])).toThrow(InvalidRepositoryInputError);
  });

  it('should throw InvalidRepositoryInputError for empty inputs', () => {
    expect(() => parser.parse([])).toThrow(InvalidRepositoryInputError);
  });

  it('should throw InvalidRepositoryInputError for invalid JSON strings', () => {
    expect(() => parser.parse('{ malformed json')).toThrow(InvalidRepositoryInputError);
  });
});
