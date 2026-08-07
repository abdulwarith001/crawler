import fs from 'node:fs/promises';
import fsSync from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import { ExtractorConfig } from '../config/extractorConfig.js';
import { ExtractedStackDataset, ExtractedStackDatasetSchema } from '../types/index.js';

/**
 * StackExtractorStorage Subsystem:
 * Manages scanning raw Stack Overflow datasets from output/stackoverflow/ and saving validated extracted JSON
 * records to output/extracted/stackoverflow/{question_id}.json.
 */
export class StackExtractorStorage {
  private readonly inputDir: string;
  private readonly outputDir: string;

  constructor(config: ExtractorConfig) {
    this.inputDir = config.inputDir;
    this.outputDir = config.outputDir;
  }

  /**
   * Scans input directory for raw Stack Overflow JSON dataset files.
   *
   * @returns Array of relative filenames (e.g. ["reactjs.json"])
   */
  public async listRawDatasets(): Promise<string[]> {
    try {
      const files = await fs.readdir(this.inputDir);
      return files.filter((f) => f.endsWith('.json') || f.endsWith('.jsonl'));
    } catch {
      return [];
    }
  }

  /**
   * Streams raw Stack Overflow question objects line-by-line with low memory overhead.
   *
   * @param filename JSON or JSONL filename inside inputDir
   * @yields Raw question items
   */
  public async *streamPages(filename: string): AsyncGenerator<any, void, unknown> {
    const filePath = path.join(this.inputDir, filename);
    try {
      if (filename.endsWith('.jsonl')) {
        const fileStream = fsSync.createReadStream(filePath, { encoding: 'utf-8' });
        const rl = readline.createInterface({ input: fileStream, crlfDelay: Infinity });

        for await (const line of rl) {
          if (line && line.trim().length > 0) {
            try {
              yield JSON.parse(line);
            } catch {
              // Ignore incomplete lines from interrupted writes
            }
          }
        }
        return;
      }

      const content = await fs.readFile(filePath, 'utf-8');
      const data = JSON.parse(content);
      const questions = Array.isArray(data)
        ? data
        : Array.isArray(data.items)
        ? data.items
        : Array.isArray(data.questions)
        ? data.questions
        : [data];
      for (const q of questions) {
        yield q;
      }
    } catch (err: any) {
      console.warn(`[Storage Warning] Error reading raw dataset file "${filename}":`, err?.message || String(err));
    }
  }

  /**
   * Reads raw Stack Overflow dataset from disk.
   *
   * @param filename JSON filename inside inputDir
   * @returns Parsed JSON object or null if not found
   */
  public async readRawDataset(filename: string): Promise<any | null> {
    const filePath = path.join(this.inputDir, filename);
    try {
      if (filename.endsWith('.jsonl')) {
        const fileStream = fsSync.createReadStream(filePath, { encoding: 'utf-8' });
        const rl = readline.createInterface({ input: fileStream, crlfDelay: Infinity });
        const questions: any[] = [];

        for await (const line of rl) {
          if (line && line.trim().length > 0) {
            try {
              questions.push(JSON.parse(line));
            } catch {}
          }
        }

        const tag = filename.replace('.jsonl', '');
        return {
          tag,
          totalQuestions: questions.length,
          collectedAt: new Date().toISOString(),
          questions,
        };
      }

      const content = await fs.readFile(filePath, 'utf-8');
      return JSON.parse(content);
    } catch (err: any) {
      console.warn(`[Storage Warning] Error reading raw dataset file "${filename}":`, err?.message || String(err));
      return null;
    }
  }

  /**
   * Appends an ExtractedStackDataset question payload directly to output/extracted/stackoverflow/{slug}.jsonl.
   *
   * @param dataset ExtractedStackDataset object
   * @param tagSlug Tag slug string
   */
  public async appendExtractedDataset(dataset: ExtractedStackDataset, tagSlug: string): Promise<string> {
    const validated = ExtractedStackDatasetSchema.parse(dataset);
    const cleanSlug = tagSlug.replace(/[^a-zA-Z0-9_-]/g, '_').toLowerCase();
    await fs.mkdir(this.outputDir, { recursive: true });

    const filePath = path.join(this.outputDir, `${cleanSlug}.jsonl`);
    const line = JSON.stringify(validated) + '\n';
    await fs.appendFile(filePath, line, 'utf-8');

    return filePath;
  }

  /**
   * Reads previously extracted Question IDs from disk for StackOverflow resume support.
   */
  public async loadExtractedQuestionIds(tagSlug: string): Promise<Set<number>> {
    const extractedIds = new Set<number>();
    const cleanSlug = tagSlug.replace(/[^a-zA-Z0-9_-]/g, '_').toLowerCase();

    // 1. Read Question IDs from tag JSONL file if it exists
    const jsonlPath = path.join(this.outputDir, `${cleanSlug}.jsonl`);
    try {
      const fileStream = fsSync.createReadStream(jsonlPath, { encoding: 'utf-8' });
      const rl = readline.createInterface({ input: fileStream, crlfDelay: Infinity });

      for await (const line of rl) {
        if (line && line.trim().length > 0) {
          try {
            const parsed = JSON.parse(line);
            if (parsed.question && parsed.question.id) {
              extractedIds.add(Number(parsed.question.id));
            }
          } catch {}
        }
      }
    } catch {}

    // 2. Read Question IDs from individual .json files from previous runs
    try {
      const files = await fs.readdir(this.outputDir);
      const jsonFiles = files.filter((f) => f.endsWith('.json'));

      for (const f of jsonFiles) {
        const id = parseInt(f.replace('.json', ''), 10);
        if (!isNaN(id)) {
          extractedIds.add(id);
        }
      }
    } catch {}

    return extractedIds;
  }

  /**
   * Validates and exports ExtractedStackDataset payload to output/extracted/stackoverflow/{question_id}.json.
   *
   * @param dataset ExtractedStackDataset object
   * @returns Output file path written
   */
  public async saveExtractedDataset(dataset: ExtractedStackDataset): Promise<string> {
    const validated = ExtractedStackDatasetSchema.parse(dataset);
    const filename = `${validated.question.id}.json`;
    const filePath = path.join(this.outputDir, filename);

    await fs.mkdir(this.outputDir, { recursive: true });
    await fs.writeFile(filePath, JSON.stringify(validated, null, 2), 'utf-8');

    return filePath;
  }
}
