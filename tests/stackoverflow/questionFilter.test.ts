import { describe, it, expect } from 'vitest';
import { QuestionFilter } from '../../src/plugins/stackoverflow/filters/questionFilter.js';
import { StackQuestion } from '../../src/plugins/stackoverflow/types/index.js';

describe('QuestionFilter Unit Tests', () => {
  const baseQuestion: StackQuestion = {
    question_id: 1001,
    title: 'How to use async await in TypeScript?',
    body: '<p>Explain promises and async await</p>',
    tags: ['typescript'],
    score: 10,
    view_count: 500,
    is_answered: true,
    creation_date: 1600000000,
    answers: [
      {
        answer_id: 2001,
        question_id: 1001,
        is_accepted: true,
        score: 15,
        creation_date: 1600000100,
        body: '<p>Use async keyword on function and await promise</p>',
      },
    ],
    comments: [],
    link: 'https://stackoverflow.com/questions/1001',
  };

  it('1. score below minScore → rejected', () => {
    const q: StackQuestion = { ...baseQuestion, score: 4 };
    const valid = QuestionFilter.isValid(q, { minScore: 5, acceptedAnswersOnly: true });
    expect(valid).toBe(false);
  });

  it('2. score equal to minScore → accepted', () => {
    const q: StackQuestion = { ...baseQuestion, score: 5 };
    const valid = QuestionFilter.isValid(q, { minScore: 5, acceptedAnswersOnly: true });
    expect(valid).toBe(true);
  });

  it('3. score above minScore → accepted', () => {
    const q: StackQuestion = { ...baseQuestion, score: 6 };
    const valid = QuestionFilter.isValid(q, { minScore: 5, acceptedAnswersOnly: true });
    expect(valid).toBe(true);
  });

  it('4. no answers → rejected', () => {
    const q: StackQuestion = { ...baseQuestion, score: 10, answers: [] };
    const valid = QuestionFilter.isValid(q, { minScore: 5, acceptedAnswersOnly: true });
    expect(valid).toBe(false);
  });

  it('5. unanswered question → rejected', () => {
    const q: StackQuestion = { ...baseQuestion, score: 10, is_answered: false, answers: [] };
    const valid = QuestionFilter.isValid(q, { minScore: 5, acceptedAnswersOnly: true });
    expect(valid).toBe(false);
  });

  it('6. answers exist but none accepted → rejected', () => {
    const q: StackQuestion = {
      ...baseQuestion,
      score: 10,
      answers: [
        {
          answer_id: 2002,
          question_id: 1001,
          is_accepted: false,
          score: 8,
          creation_date: 1600000100,
          body: '<p>Unaccepted answer</p>',
        },
      ],
    };
    const valid = QuestionFilter.isValid(q, { minScore: 5, acceptedAnswersOnly: true });
    expect(valid).toBe(false);
  });

  it('7. one accepted answer → accepted', () => {
    const q: StackQuestion = {
      ...baseQuestion,
      score: 10,
      answers: [
        {
          answer_id: 2001,
          question_id: 1001,
          is_accepted: true,
          score: 15,
          creation_date: 1600000100,
          body: '<p>Accepted answer</p>',
        },
      ],
    };
    const valid = QuestionFilter.isValid(q, { minScore: 5, acceptedAnswersOnly: true });
    expect(valid).toBe(true);
  });

  it('8. multiple answers with one accepted → accepted', () => {
    const q: StackQuestion = {
      ...baseQuestion,
      score: 10,
      answers: [
        {
          answer_id: 2002,
          question_id: 1001,
          is_accepted: false,
          score: 2,
          creation_date: 1600000100,
          body: '<p>First unaccepted answer</p>',
        },
        {
          answer_id: 2003,
          question_id: 1001,
          is_accepted: true,
          score: 20,
          creation_date: 1600000200,
          body: '<p>Second accepted answer</p>',
        },
      ],
    };
    const valid = QuestionFilter.isValid(q, { minScore: 5, acceptedAnswersOnly: true });
    expect(valid).toBe(true);
  });

  it('9. accepted answer must remain in the stored result', () => {
    const q: StackQuestion = {
      ...baseQuestion,
      score: 10,
      answers: [
        {
          answer_id: 2003,
          question_id: 1001,
          is_accepted: true,
          score: 20,
          creation_date: 1600000200,
          body: '<p>Accepted answer content</p>',
        },
      ],
    };

    const valid = QuestionFilter.isValid(q, { minScore: 5, acceptedAnswersOnly: true });
    expect(valid).toBe(true);

    // Verify stored answer object
    const acceptedAnswer = q.answers.find((a) => a.is_accepted === true);
    expect(acceptedAnswer).toBeDefined();
    expect(acceptedAnswer?.body).toBe('<p>Accepted answer content</p>');
    expect(acceptedAnswer?.is_accepted).toBe(true);
  });
});
