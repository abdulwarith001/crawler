import { parentPort, workerData } from 'node:worker_threads';
import { createReadStream, createWriteStream, existsSync } from 'node:fs';
import readline from 'node:readline';
import crypto from 'node:crypto';
import path from 'node:path';
import fs from 'node:fs/promises';
import { CorpusDocument } from '../../corpus/types/index.js';
import { QualityScorer } from '../engine/qualityScorer.js';
import { SimHashStrategy } from '../strategies/simHashStrategy.js';
import { MinHashLshStrategy } from '../strategies/minHashLshStrategy.js';
import { CodeSimilarityStrategy } from '../strategies/codeSimilarityStrategy.js';

export interface DocumentFingerprint {
  id: string;
  source: string;
  exactHash: string;
  normalizedHash: string;
  simHash?: string;
  minHashSignature?: number[];
  astHash?: string;
  tokens: number;
  qualityScore: number;
}

export interface WorkerPass1Payload {
  mode: 'pass1_fingerprint';
  files: string[];
}

export interface WorkerPass2Payload {
  mode: 'pass2_write';
  files: string[];
  duplicateIds: string[];
  outputDir: string;
}

const qualityScorer = new QualityScorer();
const simHashStrategy = new SimHashStrategy();
const minHashStrategy = new MinHashLshStrategy();
const codeSimilarityStrategy = new CodeSimilarityStrategy();

function computeExactHash(text: string): string {
  return crypto.createHash('sha256').update(text).digest('hex');
}

function computeNormalizedHash(text: string): string {
  const normalized = text
    .toLowerCase()
    .split('\n')
    .map((line) => line.replace(/[\r\t ]+/g, ' ').trim())
    .filter((line) => line.length > 0)
    .join('\n')
    .trim();
  return crypto.createHash('sha256').update(normalized).digest('hex');
}

function estimateTokens(doc: CorpusDocument): number {
  const docAny = doc as any;
  return Number(docAny.estimatedTokens || docAny.metadata?.estimatedTokens || Math.ceil(((doc.text?.length || 0) + (docAny.fullText?.length || 0)) / 4)) || 0;
}

async function runPass1(files: string[]) {
  const fingerprints: DocumentFingerprint[] = [];
  let processedCount = 0;

  for (const filePath of files) {
    if (!existsSync(filePath)) continue;
    const fileStream = createReadStream(filePath, { encoding: 'utf-8' });
    const rl = readline.createInterface({ input: fileStream, crlfDelay: Infinity });

    for await (const line of rl) {
      const trimmed = line.trim();
      if (!trimmed) continue;

      try {
        const doc: CorpusDocument = JSON.parse(trimmed);
        const text = doc.text || (doc as any).fullText || '';
        if (!text) continue;

        const source = (doc.source || doc.plugin || 'unknown').toLowerCase();
        const exactHash = computeExactHash(text);
        const normalizedHash = computeNormalizedHash(text);
        const tokens = estimateTokens(doc);
        const qualityScore = qualityScorer.scoreDocument(doc);

        const fp: DocumentFingerprint = {
          id: doc.id,
          source,
          exactHash,
          normalizedHash,
          tokens,
          qualityScore,
        };

        // Source-specific signatures
        if (source === 'github') {
          const simRes = simHashStrategy.checkAndIndex(doc);
          fp.simHash = simRes.signature;
          const codeRes = codeSimilarityStrategy.checkAndIndex(doc);
          fp.astHash = codeRes.signature;
        } else if (source === 'documentation' || source === 'devdocs' || source === 'wikipedia_dump') {
          const simRes = simHashStrategy.checkAndIndex(doc);
          fp.simHash = simRes.signature;
        } else if (source === 'stackoverflow' || source === 'reddit' || source === 'commoncrawl') {
          const minRes = minHashStrategy.checkAndIndex(doc);
          fp.simHash = minRes.signature;
        }

        fingerprints.push(fp);
        processedCount++;

        if (fingerprints.length >= 2500) {
          parentPort?.postMessage({ type: 'fingerprints', batch: fingerprints, count: processedCount });
          fingerprints.length = 0;
        }
      } catch {
        // Skip malformed line
      }
    }
  }

  if (fingerprints.length > 0) {
    parentPort?.postMessage({ type: 'fingerprints', batch: fingerprints, count: processedCount });
  }

  parentPort?.postMessage({ type: 'pass1_done', totalProcessed: processedCount });
}

async function runPass2(files: string[], duplicateIdArray: string[], outputDir: string) {
  const duplicateSet = new Set(duplicateIdArray);
  const sourceStreams: Record<string, any> = {};
  const stats: Record<string, { total: number; accepted: number; rejected: number; totalTokens: number; acceptedTokens: number; rejectedTokens: number }> = {};

  await fs.mkdir(outputDir, { recursive: true });

  for (const filePath of files) {
    if (!existsSync(filePath)) continue;
    const fileStream = createReadStream(filePath, { encoding: 'utf-8' });
    const rl = readline.createInterface({ input: fileStream, crlfDelay: Infinity });

    for await (const line of rl) {
      const trimmed = line.trim();
      if (!trimmed) continue;

      try {
        const doc: CorpusDocument = JSON.parse(trimmed);
        const source = (doc.source || doc.plugin || 'unknown').toLowerCase();
        const tokens = estimateTokens(doc);

        if (!stats[source]) {
          stats[source] = { total: 0, accepted: 0, rejected: 0, totalTokens: 0, acceptedTokens: 0, rejectedTokens: 0 };
        }
        stats[source].total++;
        stats[source].totalTokens += tokens;

        if (duplicateSet.has(doc.id)) {
          stats[source].rejected++;
          stats[source].rejectedTokens += tokens;
        } else {
          stats[source].accepted++;
          stats[source].acceptedTokens += tokens;

          if (!sourceStreams[source]) {
            const outPath = path.join(outputDir, `${source}.jsonl`);
            sourceStreams[source] = createWriteStream(outPath, { flags: 'a', encoding: 'utf-8' });
          }
          sourceStreams[source].write(trimmed + '\n');
        }
      } catch {
        // Skip malformed line
      }
    }
  }

  // Close all write streams
  await Promise.all(
    Object.values(sourceStreams).map((s: any) => new Promise((resolve) => s.end(resolve)))
  );

  parentPort?.postMessage({ type: 'pass2_done', stats });
}

if (parentPort && workerData) {
  const payload = workerData;
  if (payload.mode === 'pass1_fingerprint') {
    runPass1(payload.files).catch((err) => {
      parentPort?.postMessage({ type: 'error', error: String(err) });
    });
  } else if (payload.mode === 'pass2_write') {
    runPass2(payload.files, payload.duplicateIds, payload.outputDir).catch((err) => {
      parentPort?.postMessage({ type: 'error', error: String(err) });
    });
  }
}
