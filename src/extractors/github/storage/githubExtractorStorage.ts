import fs from 'node:fs/promises';
import fsSync from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import { ExtractorConfig } from '../config/extractorConfig.js';
import { ExtractedRepoDataset, ExtractedRepoDatasetSchema } from '../types/index.js';

/**
 * GitHubExtractorStorage Subsystem:
 * Manages scanning raw GitHub datasets from output/github/ and saving validated extracted JSON
 * records to output/extracted/github/{owner}_{repo}.json.
 */
export class GitHubExtractorStorage {
  private readonly inputDir: string;
  private readonly outputDir: string;

  constructor(config: ExtractorConfig) {
    this.inputDir = config.inputDir;
    this.outputDir = config.outputDir;
  }

  /**
   * Scans input directory for raw repository JSON files.
   *
   * @returns Array of relative filenames (e.g. ["facebook_react.json"])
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
   * Streams raw GitHub repository dataset objects line-by-line or object-by-object.
   *
   * @param filename JSON or JSONL filename inside inputDir
   * @yields Raw repository items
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
      const repos = Array.isArray(data) ? data : [data];
      for (const r of repos) {
        yield r;
      }
    } catch (err: any) {
      console.warn(`[Storage Warning] Error reading raw dataset file "${filename}":`, err?.message || String(err));
    }
  }

  /**
   * Reads raw repository JSON dataset from disk.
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
        const repos: any[] = [];

        for await (const line of rl) {
          if (line && line.trim().length > 0) {
            try {
              repos.push(JSON.parse(line));
            } catch {}
          }
        }
        return repos;
      }

      const content = await fs.readFile(filePath, 'utf-8');
      return JSON.parse(content);
    } catch (err: any) {
      console.warn(`[Storage Warning] Error reading raw dataset file "${filename}":`, err?.message || String(err));
      return null;
    }
  }

  /**
   * Reads previously extracted repository slugs (owner/repo) from disk for GitHub resume support.
   */
  public async loadExtractedRepos(): Promise<Set<string>> {
    const extracted = new Set<string>();
    try {
      const files = await fs.readdir(this.outputDir);
      for (const f of files) {
        if (f.endsWith('.json')) {
          const filePath = path.join(this.outputDir, f);
          try {
            const stats = await fs.stat(filePath);
            if (stats.size > 100) {
              extracted.add(f.replace('.json', '').toLowerCase());
            } else {
              // Clean up 0-byte or corrupted files from aborted writes
              await fs.unlink(filePath).catch(() => {});
            }
          } catch {
            // ignore
          }
        }
      }
    } catch {}
    return extracted;
  }

  /**
   * Validates and exports ExtractedRepoDataset payload to output/extracted/github/{owner}_{repo}.json.
   *
   * @param dataset ExtractedRepoDataset object
   * @returns Output file path written
   */
  public async saveExtractedDataset(dataset: ExtractedRepoDataset): Promise<string> {
    const validated = ExtractedRepoDatasetSchema.parse(dataset);
    const slug = `${validated.repository.owner}_${validated.repository.repo}`.toLowerCase();
    const filePath = path.join(this.outputDir, `${slug}.json`);

    await fs.mkdir(this.outputDir, { recursive: true });
    try {
      await fs.writeFile(filePath, JSON.stringify(validated), 'utf-8');
    } catch (err) {
      await fs.unlink(filePath).catch(() => {});
      throw err;
    }

    return filePath;
  }
}
