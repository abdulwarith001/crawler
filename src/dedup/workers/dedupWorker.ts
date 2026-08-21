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

async function processSingleFilePass1(filePath: string) {
  if (!existsSync(filePath)) {
    process.send?.({ type: 'file_processed_pass1', filePath, fingerprints: [], processedCount: 0 });
    return;
  }

  const fingerprints: DocumentFingerprint[] = [];
  let processedCount = 0;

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
    } catch {
      // Skip malformed line
    }
  }

  process.send?.({ type: 'file_processed_pass1', filePath, fingerprints, processedCount });
}

let activeDuplicateSet: Set<string> | null = null;
let activeOutputDir: string = 'output/deduplicated';

async function initPass2Worker(auditLogPath: string, outputDir: string) {
  activeOutputDir = outputDir;
  activeDuplicateSet = new Set<string>();

  if (existsSync(auditLogPath)) {
    const fileStream = createReadStream(auditLogPath, { encoding: 'utf-8' });
    const rl = readline.createInterface({ input: fileStream, crlfDelay: Infinity });

    for await (const line of rl) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      try {
        const record = JSON.parse(trimmed);
        const id = record.documentId || record.duplicateId || record.duplicateDocId || record.id || record.docId;
        if (id) {
          activeDuplicateSet.add(id);
        }
      } catch {
        // Skip malformed lines
      }
    }
  }

  process.send?.({ type: 'pass2_initialized', count: activeDuplicateSet.size });
}

async function processSingleFilePass2(filePath: string, outputDir = activeOutputDir) {
  const duplicateSet = activeDuplicateSet || new Set();
  const sourceStreams: Record<string, any> = {};
  const stats: Record<string, { total: number; accepted: number; rejected: number; totalTokens: number; acceptedTokens: number; rejectedTokens: number }> = {};

  await fs.mkdir(outputDir, { recursive: true });

  if (existsSync(filePath)) {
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

  process.send?.({ type: 'file_processed_pass2', filePath, stats });
}

process.on('message', (msg: any) => {
  if (msg.mode === 'process_file_pass1') {
    processSingleFilePass1(msg.filePath).catch((err) => {
      process.send?.({ type: 'error', error: String(err) });
    });
  } else if (msg.mode === 'init_pass2') {
    initPass2Worker(msg.auditLogPath, msg.outputDir).catch((err) => {
      process.send?.({ type: 'error', error: String(err) });
    });
  } else if (msg.mode === 'process_file_pass2') {
    processSingleFilePass2(msg.filePath, msg.outputDir).catch((err) => {
      process.send?.({ type: 'error', error: String(err) });
    });
  }
});
