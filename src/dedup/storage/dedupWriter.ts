import fs from 'node:fs/promises';
import path from 'node:path';
import { CorpusDocument, CorpusDocumentSchema } from '../../corpus/types/index.js';
import { DedupReport, DedupReportSchema } from '../types/index.js';

/**
 * DedupWriter Subsystem:
 * Writes unique CorpusDocument objects to output/deduplicated/deduplicated.jsonl
 * and outputs audit report metrics to output/deduplicated/duplicates_removed.json.
 */
export class DedupWriter {
  /**
   * Initializes target output file (creates parent directory and overwrites previous content).
   *
   * @param outputPath Path to output file
   */
  public async initOutputFile(outputPath = 'output/deduplicated/deduplicated.jsonl'): Promise<void> {
    await fs.mkdir(path.dirname(outputPath), { recursive: true });
    await fs.writeFile(outputPath, '', 'utf-8');
  }

  /**
   * Appends single CorpusDocument to the output file.
   *
   * @param doc Unique CorpusDocument payload
   * @param outputPath Path to output JSONL file
   */
  public async writeDocument(doc: CorpusDocument, outputPath = 'output/deduplicated/deduplicated.jsonl'): Promise<void> {
    const validatedDoc = CorpusDocumentSchema.parse(doc);
    const line = `${JSON.stringify(validatedDoc)}\n`;
    await fs.appendFile(outputPath, line, 'utf-8');
  }

  /**
   * Batch appends multiple unique CorpusDocument objects to the output file.
   *
   * @param docs Array of unique CorpusDocument objects
   * @param outputPath Path to output JSONL file
   */
  public async writeDocuments(docs: CorpusDocument[], outputPath = 'output/deduplicated/deduplicated.jsonl'): Promise<number> {
    if (!docs || docs.length === 0) return 0;

    await fs.mkdir(path.dirname(outputPath), { recursive: true });

    const lines = docs
      .map((doc) => JSON.stringify(CorpusDocumentSchema.parse(doc)))
      .join('\n') + '\n';

    await fs.appendFile(outputPath, lines, 'utf-8');
    return docs.length;
  }

  /**
   * Saves audit metrics report to output/deduplicated/duplicates_removed.json.
   *
   * @param report DedupReport metrics payload
   * @param reportPath Path to output JSON report file
   */
  public async writeReport(report: DedupReport, reportPath = 'output/deduplicated/duplicates_removed.json'): Promise<void> {
    const validatedReport = DedupReportSchema.parse(report);
    await fs.mkdir(path.dirname(reportPath), { recursive: true });
    await fs.writeFile(reportPath, JSON.stringify(validatedReport, null, 2), 'utf-8');
  }
}
