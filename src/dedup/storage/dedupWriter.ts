import fsSync from 'node:fs';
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
   * Cleans any previous per-source .jsonl files in output directory.
   */
  public async initPerSourceDirectory(baseDir = 'output/deduplicated', inputPath?: string): Promise<void> {
    await fs.mkdir(baseDir, { recursive: true });
    try {
      const files = await fs.readdir(baseDir);
      const absInput = inputPath ? path.resolve(inputPath) : '';
      for (const f of files) {
        const full = path.resolve(path.join(baseDir, f));
        if (f.endsWith('.jsonl') && f !== 'duplicates_removed_log.jsonl' && full !== absInput) {
          await fs.unlink(full);
        }
      }
    } catch {
      // Ignore directory read errors
    }
  }

  /**
   * Batch appends multiple unique CorpusDocument objects into their respective per-source JSONL files.
   * Uses streaming to avoid V8 string length limits on large documents (e.g. books).
   *
   * @param docs Array of unique CorpusDocument objects
   * @param baseDir Base output directory for per-source files (default 'output/deduplicated')
   */
  public async writePerSourceDocuments(docs: CorpusDocument[], baseDir = 'output/deduplicated'): Promise<void> {
    if (!docs || docs.length === 0) return;

    await fs.mkdir(baseDir, { recursive: true });

    const bySource: Record<string, string[]> = {};
    for (const doc of docs) {
      const src = (doc.source || doc.plugin || 'unknown').toLowerCase();
      if (!bySource[src]) bySource[src] = [];
      bySource[src].push(JSON.stringify(doc));
    }

    for (const [src, lines] of Object.entries(bySource)) {
      const srcPath = path.join(baseDir, `${src}.jsonl`);
      const stream = fsSync.createWriteStream(srcPath, { flags: 'a', encoding: 'utf-8' });
      for (const line of lines) {
        stream.write(line + '\n');
      }
      stream.end();
      await new Promise<void>((resolve, reject) => {
        stream.on('finish', () => resolve());
        stream.on('error', (err) => reject(err));
      });
    }
  }

  /**
   * Initializes the duplicate audit log file.
   */
  public async initAuditLog(auditLogPath = 'output/deduplicated/duplicates_removed_log.jsonl'): Promise<void> {
    await fs.mkdir(path.dirname(auditLogPath), { recursive: true });
    await fs.writeFile(auditLogPath, '', 'utf-8');
  }

  /**
   * Batch appends excluded duplicate records to the audit log JSONL file using streaming.
   */
  public async writeAuditRecords(records: any[], auditLogPath = 'output/deduplicated/duplicates_removed_log.jsonl'): Promise<void> {
    if (!records || records.length === 0) return;
    await fs.mkdir(path.dirname(auditLogPath), { recursive: true });
    const stream = fsSync.createWriteStream(auditLogPath, { flags: 'a', encoding: 'utf-8' });
    for (const r of records) {
      stream.write(JSON.stringify(r) + '\n');
    }
    stream.end();
    await new Promise<void>((resolve, reject) => {
      stream.on('finish', () => resolve());
      stream.on('error', (err) => reject(err));
    });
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
