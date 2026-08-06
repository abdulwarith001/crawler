import { DedupReader } from '../storage/dedupReader.js';
import { CorpusDocument } from '../../corpus/types/index.js';

/**
 * DedupPipeline Subsystem:
 * Manages processing sequence for streaming input corpus documents.
 */
export class DedupPipeline {
  constructor(private readonly reader: DedupReader) {}

  /**
   * Streams input corpus documents asynchronously line-by-line.
   *
   * @param inputPath Path to input corpus JSONL file
   * @returns AsyncIterableIterator of CorpusDocument objects
   */
  public stream(inputPath: string): AsyncIterableIterator<CorpusDocument> {
    return this.reader.streamCorpus(inputPath);
  }
}
