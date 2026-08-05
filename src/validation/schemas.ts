import { z } from 'zod';

export interface ValidationResult<T> {
  success: boolean;
  data?: T;
  error?: string;
}

/**
 * RecordValidator responsibility:
 * Provides safe Zod validation for raw extracted plugin records.
 */
export class RecordValidator {
  /**
   * Validates an extracted record against an optional Zod schema.
   * Guaranteed never to throw an exception; returns structured ValidationResult.
   *
   * @param rawData Data output by plugin
   * @param schema Optional Zod schema for strict validation
   */
  static validate<T>(rawData: unknown, schema?: z.ZodType<T>): ValidationResult<T> {
    if (rawData === null || rawData === undefined) {
      return { success: false, error: 'Extracted record is null or undefined' };
    }

    if (!schema) {
      // Basic fallback object check if no explicit schema is provided
      if (typeof rawData === 'object') {
        return { success: true, data: rawData as T };
      }
      return { success: false, error: 'Extracted record must be an object' };
    }

    const parseResult = schema.safeParse(rawData);
    if (parseResult.success) {
      return { success: true, data: parseResult.data };
    }

    const issueMessages = parseResult.error.issues
      .map((issue) => `${issue.path.join('.') || 'root'}: ${issue.message}`)
      .join('; ');

    return {
      success: false,
      error: `Validation failed - ${issueMessages}`,
    };
  }
}
