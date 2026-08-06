import { describe, it, expect } from 'vitest';
import { QAClassifier } from '../../../src/extractors/stackoverflow/classification/qaClassifier.js';

describe('QAClassifier Subsystem', () => {
  const classifier = new QAClassifier();

  it('should separate accepted answer, community answers, and nested comments correctly', () => {
    const rawQuestion = {
      question_id: 100,
      title: 'How to sort array in JS?',
      comments: [
        {
          comment_id: 1,
          body: 'Check MDN docs',
          score: 2,
          owner: { display_name: 'alice' },
        },
      ],
      answers: [
        {
          answer_id: 201,
          body: 'Use Array.prototype.sort()',
          score: 15,
          is_accepted: true,
          owner: { display_name: 'bob' },
          comments: [
            {
              comment_id: 2,
              body: 'Works great!',
              score: 4,
              owner: { display_name: 'charlie' },
            },
          ],
        },
        {
          answer_id: 202,
          body: 'Use lodash sortBy',
          score: 3,
          is_accepted: false,
          owner: { display_name: 'dave' },
        },
      ],
    };

    const classified = classifier.classifyAnswersAndComments(rawQuestion);

    expect(classified.acceptedAnswer?.id).toBe(201);
    expect(classified.acceptedAnswer?.isAccepted).toBe(true);
    expect(classified.acceptedAnswer?.owner?.name).toBe('bob');

    expect(classified.answers).toHaveLength(1);
    expect(classified.answers[0].id).toBe(202);

    expect(classified.allComments).toHaveLength(2);
    expect(classified.allComments[0].text).toBe('Check MDN docs');
    expect(classified.allComments[1].text).toBe('Works great!');
  });
});
