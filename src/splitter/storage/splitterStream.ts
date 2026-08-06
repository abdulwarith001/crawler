import { createReadStream } from 'node:fs';
import fs, { FileHandle } from 'node:fs/promises';
import path from 'node:path';
import readline from 'node:readline';
import crypto from 'node:crypto';
import { CorpusDocument, CorpusDocumentSchema } from '../../corpus/types/index.js';
import { SplitAssignment } from '../types/index.js';

export interface SplitFileHandles {
  jsonl: Record<SplitAssignment, FileHandle>;
  txt: Record<SplitAssignment, FileHandle>;
}

export class SplitterStream {
  /**
   * Reads total document count from corpus.jsonl in Pass 1.
   *
   * @param inputPath Path to corpus.jsonl
   * @returns Total number of document lines
   */
  public async countCorpusLines(inputPath: string): Promise<number> {
    const fileStream = createReadStream(inputPath, { encoding: 'utf-8' });
    const rl = readline.createInterface({
      input: fileStream,
      crlfDelay: Infinity,
    });

    let lineCount = 0;
    for await (const line of rl) {
      if (line && line.trim()) {
        lineCount++;
      }
    }

    return lineCount;
  }

  /**
   * Initializes target output directory and opens file handles for train, validation, test JSONL and TXT files.
   *
   * @param outputDir Target output directory (e.g. 'datasets')
   * @returns SplitFileHandles object containing open file handles
   */
  public async initSplitHandles(outputDir: string): Promise<SplitFileHandles> {
    const jsonlDir = path.join(outputDir, 'jsonl');
    const txtDir = path.join(outputDir, 'txt');

    await fs.mkdir(jsonlDir, { recursive: true });
    await fs.mkdir(txtDir, { recursive: true });

    const openJsonlHandle = async (filename: string) => {
      const filePath = path.join(jsonlDir, filename);
      return await fs.open(filePath, 'w');
    };

    const openTxtHandle = async (filename: string) => {
      const filePath = path.join(txtDir, filename);
      return await fs.open(filePath, 'w');
    };

    const trainJsonl = await openJsonlHandle('train.jsonl');
    const valJsonl = await openJsonlHandle('validation.jsonl');
    const testJsonl = await openJsonlHandle('test.jsonl');

    const trainTxt = await openTxtHandle('train.txt');
    const valTxt = await openTxtHandle('validation.txt');
    const testTxt = await openTxtHandle('test.txt');

    return {
      jsonl: {
        train: trainJsonl,
        validation: valJsonl,
        test: testJsonl,
      },
      txt: {
        train: trainTxt,
        validation: valTxt,
        test: testTxt,
      },
    };
  }

  /**
   * Formats plain text for TXT dataset export with <|endofdoc|> delimiter.
   *
   * @param text Document text
   * @returns Formatted text block
   */
  public formatTXTDocument(text: string): string {
    return `${text.trim()}\n\n<|endofdoc|>\n\n`;
  }

  /**
   * Closes all open file handles.
   *
   * @param handles SplitFileHandles object
   */
  public async closeHandles(handles: SplitFileHandles): Promise<void> {
    const assignments: SplitAssignment[] = ['train', 'validation', 'test'];
    for (const assignment of assignments) {
      if (handles.jsonl[assignment]) {
        await handles.jsonl[assignment].close();
      }
      if (handles.txt[assignment]) {
        await handles.txt[assignment].close();
      }
    }
  }

  /**
   * Reads corpus release manifest.json if present, or computes SHA-256 hash of corpus.jsonl.
   *
   * @param inputPath Path to corpus.jsonl
   * @returns Object containing corpusVersion and corpusHash
   */
  public async getCorpusMetadata(inputPath: string): Promise<{ corpusVersion: string; corpusHash: string }> {
    const corpusDir = path.dirname(inputPath);
    const manifestPath = path.join(corpusDir, 'manifest.json');
    const hashFilePath = path.join(corpusDir, 'corpus_hash.txt');

    let corpusVersion = '1.0.0';
    let corpusHash = '';

    try {
      const manifestRaw = await fs.readFile(manifestPath, 'utf-8');
      const parsed = JSON.parse(manifestRaw);
      if (parsed.version) corpusVersion = parsed.version;
      if (parsed.sha256) corpusHash = parsed.sha256;
    } catch {
      // Ignore missing manifest
    }

    if (!corpusHash) {
      try {
        const hashText = await fs.readFile(hashFilePath, 'utf-8');
        corpusHash = hashText.trim();
      } catch {
        // Calculate SHA-256 stream hash
        corpusHash = await this.computeFileSha256(inputPath);
      }
    }

    return { corpusVersion, corpusHash };
  }

  /**
   * Computes SHA-256 hash stream of a file.
   */
  private async computeFileSha256(filePath: string): Promise<string> {
    return new Promise((resolve, reject) => {
      const hash = crypto.createHash('sha256');
      const stream = createReadStream(filePath);
      stream.on('data', (data) => hash.update(data));
      stream.on('end', () => resolve(hash.digest('hex')));
      stream.on('error', (err) => reject(err));
    });
  }
}
