import { CorpusReader, DiscoveredDatasetFile } from '../storage/reader.js';

/**
 * CorpusPipeline Subsystem:
 * Manages processing sequence for discovering and reading validated dataset files.
 */
export class CorpusPipeline {
  constructor(private readonly reader: CorpusReader) {}

  /**
   * Discovers validated dataset files in target input directory.
   *
   * @param inputDir Input directory path
   * @returns Array of DiscoveredDatasetFile objects
   */
  public async discover(inputDir: string): Promise<DiscoveredDatasetFile[]> {
    return this.reader.discoverFiles(inputDir);
  }

  /**
   * Reads raw validated record objects from a dataset file.
   *
   * @param filePath Path to file
   * @returns Array of raw record objects
   */
  public async read(filePath: string): Promise<any[]> {
    return this.reader.readRecords(filePath);
  }

  /**
   * Streams raw validated record objects from a dataset file line-by-line.
   *
   * @param filePath Path to file
   * @returns AsyncIterableIterator of raw record objects
   */
  public stream(filePath: string): AsyncIterableIterator<any> {
    return this.reader.streamRecords(filePath);
  }
}
