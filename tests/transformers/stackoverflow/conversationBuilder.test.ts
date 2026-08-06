import { describe, it, expect } from 'vitest';
import { Formatter } from '../../../src/transformers/stackoverflow/formatting/formatter.js';
import { ConversationBuilder } from '../../../src/transformers/stackoverflow/formatting/conversationBuilder.js';

describe('ConversationBuilder & Formatter Subsystems', () => {
  it('should format Question, Accepted Answer, Code blocks, and Comments correctly', () => {
    const formatter = new Formatter();
    const qHeader = formatter.formatQuestion('How do I debounce a function in JS?', 'I need a clean implementation.', ['javascript', 'debounce']);
    expect(qHeader).toContain('Title: How do I debounce a function in JS?');
    expect(qHeader).toContain('Tags: javascript, debounce');

    const codeBlock = formatter.formatCodeBlocks([{ code: 'function debounce() {}', language: 'js' }]);
    expect(codeBlock).toContain('Code:\n```js\nfunction debounce() {}\n```');
  });

  it('should build complete TransformedStackDoc payload from raw extracted Stack Overflow dataset', () => {
    const builder = new ConversationBuilder();
    const rawData = {
      question_id: 1049800,
      title: 'How do I debounce a function in JavaScript?',
      tags: ['javascript', 'debounce'],
      body: 'I want to limit the rate at which a function gets called.',
      answers: [
        {
          id: 1049801,
          score: 150,
          is_accepted: true,
          body: 'Use setTimeout and clearTimeout inside a returned wrapper function.',
        },
      ],
      codeBlocks: [
        {
          language: 'js',
          code: 'function debounce(fn, ms) { let t; return (...args) => { clearTimeout(t); t = setTimeout(() => fn(...args), ms); }; }',
        },
      ],
      comments: [
        { text: 'Great explanation, works cleanly!' },
      ],
    };

    const doc = builder.buildDocument(rawData);

    expect(doc.id).toBe('stack-1049800');
    expect(doc.source).toBe('stackoverflow');
    expect(doc.title).toBe('How do I debounce a function in JavaScript?');
    expect(doc.metadata.totalAnswersIncluded).toBe(1);
    expect(doc.metadata.totalCodeBlocksIncluded).toBe(1);
    expect(doc.text).toContain('Question:');
    expect(doc.text).toContain('Accepted Answer:');
    expect(doc.text).toContain('Code:');
    expect(doc.text).toContain('Comments:');
  });
});
