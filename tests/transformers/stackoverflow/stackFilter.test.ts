import { describe, it, expect } from 'vitest';
import { StackFilter } from '../../../src/transformers/stackoverflow/filter/stackFilter.js';

describe('StackFilter Subsystem', () => {
  const filter = new StackFilter();

  it('should sanitize raw text by stripping platform metadata noise', () => {
    const raw = 'How do I debounce in JS? Asked 5 years ago Share Improve this question';
    const cleaned = filter.sanitizeText(raw);
    expect(cleaned).toBe('How do I debounce in JS?');
  });

  it('should select accepted answer over unaccepted community answers', () => {
    const answers = [
      { id: 1, score: 50, is_accepted: false, body: 'Community answer' },
      { id: 2, score: 30, is_accepted: true, body: 'Accepted answer' },
    ];

    const best = filter.selectBestAnswer(answers);
    expect(best.id).toBe(2);
    expect(best.body).toBe('Accepted answer');
  });

  it('should fall back to top-voted answer if no accepted answer exists', () => {
    const answers = [
      { id: 1, score: 10, is_accepted: false, body: 'Low vote answer' },
      { id: 2, score: 100, is_accepted: false, body: 'Top vote answer' },
    ];

    const best = filter.selectBestAnswer(answers);
    expect(best.id).toBe(2);
    expect(best.body).toBe('Top vote answer');
  });
});
