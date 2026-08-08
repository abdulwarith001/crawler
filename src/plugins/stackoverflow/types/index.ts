import { z } from 'zod';

/**
 * Zod Schema for Stack Overflow User / Owner metadata.
 */
export const StackOwnerSchema = z.object({
  user_id: z.number().int().optional(),
  display_name: z.string().default('Anonymous'),
  reputation: z.number().int().optional(),
  user_type: z.string().optional(),
  profile_image: z.string().optional(),
  link: z.string().optional(),
});

export type StackOwner = z.infer<typeof StackOwnerSchema>;

/**
 * Zod Schema for Stack Overflow Comment.
 */
export const StackCommentSchema = z.object({
  comment_id: z.number().int(),
  score: z.number().int().default(0),
  creation_date: z.number().int(),
  body: z.string().default(''),
  owner: StackOwnerSchema.optional(),
});

export type StackComment = z.infer<typeof StackCommentSchema>;

/**
 * Zod Schema for Stack Overflow Answer.
 */
export const StackAnswerSchema = z.object({
  answer_id: z.number().int(),
  question_id: z.number().int(),
  is_accepted: z.boolean().default(false),
  score: z.number().int().default(0),
  creation_date: z.number().int(),
  last_activity_date: z.number().int().optional(),
  body: z.string().default(''),
  owner: StackOwnerSchema.optional(),
  comments: z.array(StackCommentSchema).default([]),
});

export type StackAnswer = z.infer<typeof StackAnswerSchema>;

/**
 * Zod Schema for Stack Overflow Question.
 * Stores raw question metadata, body HTML, tags, accepted answer, all answers, and comments.
 * Strictly no markdown cleaning or text corpus generation at this stage.
 */
export const StackQuestionSchema = z.object({
  question_id: z.number().int(),
  title: z.string(),
  body: z.string().default(''),
  tags: z.array(z.string()).default([]),
  score: z.number().int().default(0),
  view_count: z.number().int().default(0),
  is_answered: z.boolean().default(false),
  accepted_answer_id: z.number().int().optional(),
  creation_date: z.number().int(),
  last_activity_date: z.number().int().optional(),
  owner: StackOwnerSchema.optional(),
  answers: z.array(StackAnswerSchema).default([]),
  comments: z.array(StackCommentSchema).default([]),
  link: z.string().url(),
});

export type StackQuestion = z.infer<typeof StackQuestionSchema>;

/**
 * Zod Schema for the final collected Stack Overflow Tag Dataset.
 * Saved as output/stackoverflow/{tag}.json (one file per tag).
 */
export const RawTagDatasetSchema = z.object({
  tag: z.string().min(1),
  totalQuestions: z.number().int().nonnegative(),
  collectedAt: z.string().optional(),
  fetchedAt: z.string().optional(),
  questions: z.array(StackQuestionSchema),
});

export type RawTagDataset = z.infer<typeof RawTagDatasetSchema>;
