import { z } from 'zod';

/**
 * Zod Schema for Difficulty Levels.
 */
export const DifficultySchema = z.enum(['beginner', 'intermediate', 'advanced']);
export type Difficulty = z.infer<typeof DifficultySchema>;

/**
 * Zod Schema for Question Types.
 */
export const QuestionTypeSchema = z.enum(['how-to', 'debugging', 'concept', 'error-resolution']);
export type QuestionType = z.infer<typeof QuestionTypeSchema>;

/**
 * Zod Schema for Stack Overflow User / Owner Info.
 */
export const StackUserSchema = z.object({
  id: z.number().int().optional(),
  name: z.string(),
  reputation: z.number().int().nonnegative().optional(),
  profileUrl: z.string().optional(),
});

export type StackUser = z.infer<typeof StackUserSchema>;

/**
 * Zod Schema for Comments on Questions or Answers.
 */
export const StackCommentSchema = z.object({
  id: z.number().int(),
  text: z.string(),
  score: z.number().int().default(0),
  owner: StackUserSchema.optional(),
  createdAt: z.string(),
});

export type StackComment = z.infer<typeof StackCommentSchema>;

/**
 * Zod Schema for Answers.
 */
export const StackAnswerSchema = z.object({
  id: z.number().int(),
  body: z.string(),
  score: z.number().int().default(0),
  isAccepted: z.boolean().default(false),
  owner: StackUserSchema.optional(),
  createdAt: z.string(),
  comments: z.array(StackCommentSchema).default([]),
});

export type StackAnswer = z.infer<typeof StackAnswerSchema>;

/**
 * Zod Schema for Extracted Code Snippets & Blocks.
 */
export const StackCodeBlockSchema = z.object({
  language: z.string(),
  code: z.string(),
  html: z.string(),
  isInline: z.boolean().default(false),
});

export type StackCodeBlock = z.infer<typeof StackCodeBlockSchema>;

/**
 * Zod Schema for Stack Overflow Question.
 */
export const StackQuestionSchema = z.object({
  id: z.number().int(),
  title: z.string(),
  body: z.string(),
  score: z.number().int().default(0),
  views: z.number().int().nonnegative().default(0),
  tags: z.array(z.string()).default([]),
  owner: StackUserSchema.optional(),
  createdAt: z.string(),
  detectedLanguage: z.string().default('Unknown'),
  detectedFramework: z.string().optional(),
  questionType: QuestionTypeSchema.default('how-to'),
  difficulty: DifficultySchema.default('intermediate'),
  apiLibrary: z.string().optional(),
});

export type StackQuestion = z.infer<typeof StackQuestionSchema>;

/**
 * Zod Schema for Extraction Metrics Metadata.
 */
export const StackMetadataSchema = z.object({
  extractedAt: z.string(),
  totalAnswers: z.number().int().nonnegative(),
  totalComments: z.number().int().nonnegative(),
  totalCodeBlocks: z.number().int().nonnegative(),
});

export type StackMetadata = z.infer<typeof StackMetadataSchema>;

/**
 * Zod Schema for the complete Extracted Stack Overflow Dataset.
 * Saved to output/extracted/stackoverflow/{question_id}.json.
 */
export const ExtractedStackDatasetSchema = z.object({
  question: StackQuestionSchema,
  acceptedAnswer: StackAnswerSchema.nullable().optional(),
  answers: z.array(StackAnswerSchema),
  comments: z.array(StackCommentSchema),
  codeBlocks: z.array(StackCodeBlockSchema),
  metadata: StackMetadataSchema,
});

export type ExtractedStackDataset = z.infer<typeof ExtractedStackDatasetSchema>;
