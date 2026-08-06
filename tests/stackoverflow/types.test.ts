import { describe, it, expect } from 'vitest';
import {
  StackOwnerSchema,
  StackCommentSchema,
  StackAnswerSchema,
  StackQuestionSchema,
  RawTagDatasetSchema,
} from '../../src/plugins/stackoverflow/types/index.js';

describe('Stack Overflow Domain Types & Zod Schemas', () => {
  it('should validate a complete StackOverflow owner metadata object', () => {
    const ownerData = {
      user_id: 998877,
      display_name: 'Dan Abramov',
      reputation: 250000,
      user_type: 'registered',
      profile_image: 'https://example.com/avatar.jpg',
      link: 'https://stackoverflow.com/users/998877/dan-abramov',
    };

    const parsed = StackOwnerSchema.parse(ownerData);
    expect(parsed.user_id).toBe(998877);
    expect(parsed.display_name).toBe('Dan Abramov');
    expect(parsed.reputation).toBe(250000);
  });

  it('should validate a StackOverflow answer with comments and owner metadata', () => {
    const answerData = {
      answer_id: 101,
      question_id: 500,
      is_accepted: true,
      score: 150,
      creation_date: 1600000000,
      body: '<p>Use <code>useState</code> hook for local state.</p>',
      owner: {
        user_id: 123,
        display_name: 'ReactDev',
      },
      comments: [
        {
          comment_id: 1,
          score: 5,
          creation_date: 1600000100,
          body: 'Great answer!',
        },
      ],
    };

    const parsed = StackAnswerSchema.parse(answerData);
    expect(parsed.answer_id).toBe(101);
    expect(parsed.is_accepted).toBe(true);
    expect(parsed.comments.length).toBe(1);
    expect(parsed.comments[0].body).toBe('Great answer!');
  });

  it('should validate a complete StackQuestion record', () => {
    const questionData = {
      question_id: 500,
      title: 'How to use hooks in React?',
      body: '<p>Can someone explain useState?</p>',
      tags: ['reactjs', 'javascript'],
      score: 85,
      view_count: 10200,
      is_answered: true,
      accepted_answer_id: 101,
      creation_date: 1599990000,
      owner: {
        user_id: 456,
        display_name: 'Learner',
      },
      answers: [
        {
          answer_id: 101,
          question_id: 500,
          is_accepted: true,
          score: 150,
          creation_date: 1600000000,
          body: '<p>Use useState</p>',
        },
      ],
      comments: [],
      link: 'https://stackoverflow.com/questions/500/how-to-use-hooks-in-react',
    };

    const parsed = StackQuestionSchema.parse(questionData);
    expect(parsed.question_id).toBe(500);
    expect(parsed.tags).toContain('reactjs');
    expect(parsed.answers.length).toBe(1);
    expect(parsed.accepted_answer_id).toBe(101);
  });

  it('should validate a complete RawTagDataset', () => {
    const datasetData = {
      tag: 'reactjs',
      totalQuestions: 1,
      collectedAt: '2026-08-06T12:00:00.000Z',
      questions: [
        {
          question_id: 500,
          title: 'How to use hooks in React?',
          body: '<p>Can someone explain useState?</p>',
          tags: ['reactjs'],
          score: 85,
          view_count: 10200,
          is_answered: true,
          creation_date: 1599990000,
          answers: [],
          comments: [],
          link: 'https://stackoverflow.com/questions/500/how-to-use-hooks-in-react',
        },
      ],
    };

    const parsed = RawTagDatasetSchema.parse(datasetData);
    expect(parsed.tag).toBe('reactjs');
    expect(parsed.totalQuestions).toBe(1);
    expect(parsed.questions[0].title).toBe('How to use hooks in React?');
  });
});
