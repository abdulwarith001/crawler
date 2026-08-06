import { describe, it, expect } from 'vitest';
import {
  DifficultySchema,
  QuestionTypeSchema,
  ExtractedStackDatasetSchema,
} from '../../../src/extractors/stackoverflow/types/index.js';

describe('Stack Overflow Extractor Domain Types & Zod Schemas', () => {
  it('should validate Difficulty and QuestionType enums correctly', () => {
    expect(DifficultySchema.parse('beginner')).toBe('beginner');
    expect(DifficultySchema.parse('advanced')).toBe('advanced');
    expect(QuestionTypeSchema.parse('how-to')).toBe('how-to');
    expect(QuestionTypeSchema.parse('debugging')).toBe('debugging');
  });

  it('should validate complete ExtractedStackDataset schema payload', () => {
    const datasetData = {
      question: {
        id: 123456,
        title: 'How do I chunk an array in TypeScript?',
        body: '<p>Need a clean snippet.</p>',
        score: 45,
        views: 1200,
        tags: ['typescript', 'arrays'],
        owner: {
          id: 101,
          name: 'john_dev',
          reputation: 2500,
        },
        createdAt: '2026-01-01T00:00:00.000Z',
        detectedLanguage: 'TypeScript',
        detectedFramework: 'Node.js',
        questionType: 'how-to' as const,
        difficulty: 'beginner' as const,
      },
      acceptedAnswer: {
        id: 654321,
        body: '<pre><code>const chunk = ...</code></pre>',
        score: 98,
        isAccepted: true,
        owner: {
          id: 202,
          name: 'sarah_ts',
          reputation: 8500,
        },
        createdAt: '2026-01-01T01:00:00.000Z',
        comments: [],
      },
      answers: [],
      comments: [
        {
          id: 789,
          text: 'Great answer!',
          score: 5,
          createdAt: '2026-01-01T01:10:00.000Z',
        },
      ],
      codeBlocks: [
        {
          language: 'typescript',
          code: 'const chunk = ...',
          html: '<pre><code>const chunk = ...</code></pre>',
          isInline: false,
        },
      ],
      metadata: {
        extractedAt: '2026-08-06T14:00:00.000Z',
        totalAnswers: 1,
        totalComments: 1,
        totalCodeBlocks: 1,
      },
    };

    const parsed = ExtractedStackDatasetSchema.parse(datasetData);
    expect(parsed.question.id).toBe(123456);
    expect(parsed.acceptedAnswer?.score).toBe(98);
    expect(parsed.codeBlocks[0].language).toBe('typescript');
  });
});
