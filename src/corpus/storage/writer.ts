import fs from 'node:fs/promises';
import path from 'node:path';
import { CorpusDocument, CorpusDocumentSchema } from '../types/index.js';

export interface ReleaseManifest {
  version: string;
  releaseTimestamp: string;
  corpusFile: string;
  totalDocuments: number;
  totalEstimatedTokens?: number;
  sha256: string;
  status: string;
}

export interface CorpusStatistics {
  totalDocuments: number;
  totalCharacters: number;
  totalWords: number;
  totalEstimatedTokens: number;
  averageDocumentCharacters: number;
  averageDocumentWords: number;
  averageDocumentTokens: number;
}

export interface SourceBreakdown {
  sources: Record<string, { count: number; percentage: number; characters: number; words: number; characterPercentage: number; wordPercentage: number }>;
}

export interface LicenseReport {
  licenses: Record<string, number>;
}

/**
 * CorpusWriter Subsystem:
 * Manages writing normalized CorpusDocument payloads into output/corpus/corpus.jsonl
 * and producing official release bundle artifacts (manifest.json, statistics.json, etc.).
 */
export class CorpusWriter {
  /**
   * Initializes the corpus output file (ensures parent directory exists and overwrites previous content).
   *
   * @param outputPath Target file path (e.g. 'output/corpus/corpus.jsonl')
   */
  public async initCorpusFile(outputPath = 'output/corpus/corpus.jsonl'): Promise<void> {
    await fs.mkdir(path.dirname(outputPath), { recursive: true });
    await fs.writeFile(outputPath, '', 'utf-8');
  }

  /**
   * Appends a single CorpusDocument to the output corpus file as a JSONL line.
   *
   * @param doc Universal CorpusDocument payload
   * @param outputPath Target file path
   */
  public async writeDocument(doc: CorpusDocument, outputPath = 'output/corpus/corpus.jsonl'): Promise<void> {
    const validatedDoc = CorpusDocumentSchema.parse(doc);
    const line = `${JSON.stringify(validatedDoc)}\n`;
    await fs.appendFile(outputPath, line, 'utf-8');
  }

  /**
   * Batch appends multiple CorpusDocument payloads to the output corpus file.
   *
   * @param docs Array of CorpusDocument payloads
   * @param outputPath Target file path
   */
  public async writeDocuments(docs: CorpusDocument[], outputPath = 'output/corpus/corpus.jsonl'): Promise<number> {
    if (!docs || docs.length === 0) return 0;

    await fs.mkdir(path.dirname(outputPath), { recursive: true });

    const lines = docs.map((doc) => {
      const validatedDoc = CorpusDocumentSchema.parse(doc);
      return JSON.stringify(validatedDoc);
    }).join('\n') + '\n';

    await fs.appendFile(outputPath, lines, 'utf-8');
    return docs.length;
  }

  /**
   * Writes release manifest metadata to manifest.json.
   */
  public async writeManifest(manifest: ReleaseManifest, dirPath = 'output/corpus'): Promise<void> {
    await fs.mkdir(dirPath, { recursive: true });
    await fs.writeFile(path.join(dirPath, 'manifest.json'), JSON.stringify(manifest, null, 2), 'utf-8');
  }

  /**
   * Writes corpus statistics metrics to statistics.json.
   */
  public async writeStatistics(stats: CorpusStatistics, dirPath = 'output/corpus'): Promise<void> {
    await fs.mkdir(dirPath, { recursive: true });
    await fs.writeFile(path.join(dirPath, 'statistics.json'), JSON.stringify(stats, null, 2), 'utf-8');
  }

  /**
   * Writes source distribution metrics to source_breakdown.json.
   */
  public async writeSourceBreakdown(breakdown: SourceBreakdown, dirPath = 'output/corpus'): Promise<void> {
    await fs.mkdir(dirPath, { recursive: true });
    await fs.writeFile(path.join(dirPath, 'source_breakdown.json'), JSON.stringify(breakdown, null, 2), 'utf-8');
  }

  /**
   * Writes license distribution to license_report.json.
   */
  public async writeLicenseReport(report: LicenseReport, dirPath = 'output/corpus'): Promise<void> {
    await fs.mkdir(dirPath, { recursive: true });
    await fs.writeFile(path.join(dirPath, 'license_report.json'), JSON.stringify(report, null, 2), 'utf-8');
  }

  /**
   * Writes SHA-256 hash checksum of corpus.jsonl to corpus_hash.txt.
   */
  public async writeCorpusHash(hash: string, dirPath = 'output/corpus'): Promise<void> {
    await fs.mkdir(dirPath, { recursive: true });
    await fs.writeFile(path.join(dirPath, 'corpus_hash.txt'), `${hash}\n`, 'utf-8');
  }
}
