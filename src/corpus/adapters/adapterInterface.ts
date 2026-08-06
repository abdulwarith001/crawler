import { CorpusDocument } from '../types/index.js';

/**
 * Universal CorpusAdapter Interface Contract.
 * Each dataset plugin implements this interface to adapt its validated schema into CorpusDocument.
 */
export interface CorpusAdapter<T = any> {
  readonly plugin: string;

  /**
   * Evaluates if this adapter supports transforming the given validated record.
   *
   * @param record Validated record object
   * @returns True if adapter supports record
   */
  supports(record: unknown): boolean;

  /**
   * Transforms a validated record into Universal CorpusDocument schema.
   *
   * @param record Validated record object
   * @returns Universal CorpusDocument payload
   */
  transform(record: T): CorpusDocument;
}
