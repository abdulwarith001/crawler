import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { SFTSample, SFTDedupConfig, SFTDedupReport, DedupReviewRecord } from './types.js';

export interface SFTDeduplicatorOptions extends Partial<SFTDedupConfig> {
  previewDir?: string;
}

export class SFTDeduplicator {
  private readonly enabled: boolean;
  private readonly exactEnabled: boolean;
  private readonly normalizedEnabled: boolean;
  private readonly semanticEnabled: boolean;
  private readonly similarityThreshold: number;
  private readonly previewDir: string;

  constructor(options?: SFTDeduplicatorOptions) {
    this.enabled = options?.enabled ?? true;
    this.exactEnabled = options?.exactDeduplication ?? true;
    this.normalizedEnabled = options?.normalizedDeduplication ?? true;
    this.semanticEnabled = options?.semanticDeduplication ?? true;
    this.similarityThreshold = options?.similarityThreshold ?? 0.80;
    this.previewDir = options?.previewDir || 'output/sft/preview';
  }

  /**
   * Runs the 3-stage global deduplication pipeline over all raw candidates.
   */
  public deduplicate(candidates: SFTSample[]): {
    uniqueSamples: SFTSample[];
    report: SFTDedupReport;
    reviewRecords: DedupReviewRecord[];
  } {
    if (!this.enabled || candidates.length === 0) {
      return {
        uniqueSamples: candidates,
        report: this.emptyReport(candidates.length),
        reviewRecords: [],
      };
    }

    const totalCandidates = candidates.length;
    const reviewRecords: DedupReviewRecord[] = [];
    const sourceStats: Record<string, { candidates: number; removed: number; retained: number }> = {};

    for (const sample of candidates) {
      const src = sample.source || 'unknown';
      if (!sourceStats[src]) {
        sourceStats[src] = { candidates: 0, removed: 0, retained: 0 };
      }
      sourceStats[src].candidates++;
    }

    console.log(`[Deduplicator] Starting 3-Stage Global Deduplication on ${candidates.length} candidates...`);

    let exactCount = 0;
    let normalizedCount = 0;
    let semanticCount = 0;
    let crossSourceCount = 0;

    // Stage 1: Exact Duplicate Detection
    let pool: SFTSample[] = [];
    if (this.exactEnabled) {
      console.log(`[Deduplicator] Running Stage 1: Exact Hash Matching...`);
      const exactMap = new Map<string, SFTSample>();
      for (const sample of candidates) {
        const userMsg = this.getUserContent(sample);
        const asstMsg = this.getAssistantContent(sample);
        const hash = crypto.createHash('sha256').update(`${userMsg.trim()}|||${asstMsg.trim()}`).digest('hex');

        const existing = exactMap.get(hash);
        if (existing) {
          exactCount++;
          const selected = this.selectRepresentative(existing, sample);
          const discarded = selected.id === existing.id ? sample : existing;
          exactMap.set(hash, selected);

          if (existing.source !== sample.source) crossSourceCount++;

          reviewRecords.push({
            duplicateType: 'exact',
            duplicateOf: selected.id,
            similarity: 1.0,
            sampleA: { id: existing.id, source: existing.source, question: this.getUserContent(existing) },
            sampleB: { id: sample.id, source: sample.source, question: this.getUserContent(sample) },
            selectedRepresentative: selected.id,
            selectionReason: 'exact_hash_match_higher_quality',
          });
        } else {
          exactMap.set(hash, sample);
        }
      }
      pool = Array.from(exactMap.values());
    } else {
      pool = [...candidates];
    }

    // Stage 2: Normalized Duplicate Detection
    if (this.normalizedEnabled) {
      console.log(`[Deduplicator] Running Stage 2: Normalized Hash Matching...`);
      const normMap = new Map<string, SFTSample>();
      const normPool: SFTSample[] = [];

      for (const sample of pool) {
        const normUser = this.normalizeText(this.getUserContent(sample));
        const normAsst = this.normalizeText(this.getAssistantContent(sample));
        const hash = crypto.createHash('sha256').update(`${normUser}|||${normAsst}`).digest('hex');

        const existing = normMap.get(hash);
        if (existing) {
          normalizedCount++;
          const selected = this.selectRepresentative(existing, sample);
          normMap.set(hash, selected);

          if (existing.source !== sample.source) crossSourceCount++;

          reviewRecords.push({
            duplicateType: 'normalized',
            duplicateOf: selected.id,
            similarity: 1.0,
            sampleA: { id: existing.id, source: existing.source, question: this.getUserContent(existing) },
            sampleB: { id: sample.id, source: sample.source, question: this.getUserContent(sample) },
            selectedRepresentative: selected.id,
            selectionReason: 'normalized_hash_match_higher_quality',
          });
        } else {
          normMap.set(hash, sample);
          normPool.push(sample);
        }
      }
      pool = normPool;
    }

    // Stage 3: Semantic Duplicate Detection
    let semanticClustersCount = 0;
    let maxClusterSize = 1;

    if (this.semanticEnabled && pool.length > 1) {
      console.log(`[Deduplicator] Running Stage 3: Semantic Vector Deduplication on ${pool.length} candidates...`);
      const retained: SFTSample[] = [];
      const clusters: SFTSample[][] = [];

      // Compute token document frequencies across candidates to filter out high-frequency stopwords
      const tokenDocFreq = new Map<string, number>();
      const vectors = pool.map((s) => {
        const text = this.getUserContent(s);
        const tfVector = this.computeTfVector(text);
        for (const token of tfVector.keys()) {
          tokenDocFreq.set(token, (tokenDocFreq.get(token) || 0) + 1);
        }
        return { sample: s, textLen: text.length, tfVector };
      });

      // Filter out tokens appearing in >3% of total candidate pool (generic words)
      const maxDocFreqThreshold = Math.max(15, Math.floor(pool.length * 0.03));
      const invertedIndex = new Map<string, number[]>();
      vectors.forEach((vec, idx) => {
        for (const [token, weight] of vec.tfVector.entries()) {
          if (token.startsWith('w_') && (tokenDocFreq.get(token) || 0) <= maxDocFreqThreshold) {
            const list = invertedIndex.get(token) || [];
            list.push(idx);
            invertedIndex.set(token, list);
          }
        }
      });

      const visited = new Set<number>();

      for (let i = 0; i < vectors.length; i++) {
        if (i > 0 && i % 2000 === 0) {
          console.log(`  [Stage 3 Progress] Scanned ${i}/${vectors.length} candidates... (${semanticCount} duplicates found)`);
        }
        if (visited.has(i)) continue;
        visited.add(i);

        const currentCluster: SFTSample[] = [vectors[i].sample];

        const candidateIndices = new Set<number>();
        for (const token of vectors[i].tfVector.keys()) {
          if (token.startsWith('w_') && (tokenDocFreq.get(token) || 0) <= maxDocFreqThreshold) {
            const matches = invertedIndex.get(token) || [];
            for (const mIdx of matches) {
              if (mIdx > i && !visited.has(mIdx)) {
                // Length ratio pre-filter: questions must be within 35% length of each other
                const lenRatio = Math.abs(vectors[i].textLen - vectors[mIdx].textLen) / Math.max(vectors[i].textLen, vectors[mIdx].textLen);
                if (lenRatio <= 0.35) {
                  candidateIndices.add(mIdx);
                }
              }
            }
          }
        }

        for (const j of candidateIndices) {
          if (visited.has(j)) continue;

          const sim = this.computeCosineSimilarity(vectors[i].tfVector, vectors[j].tfVector);
          if (sim >= this.similarityThreshold) {
            visited.add(j);
            currentCluster.push(vectors[j].sample);
            semanticCount++;

            if (vectors[i].sample.source !== vectors[j].sample.source) {
              crossSourceCount++;
            }

            reviewRecords.push({
              duplicateType: 'semantic',
              duplicateOf: vectors[i].sample.id,
              similarity: Math.round(sim * 1000) / 1000,
              clusterId: `cluster_${clusters.length + 1}`,
              sampleA: {
                id: vectors[i].sample.id,
                source: vectors[i].sample.source,
                question: this.getUserContent(vectors[i].sample),
              },
              sampleB: {
                id: vectors[j].sample.id,
                source: vectors[j].sample.source,
                question: this.getUserContent(vectors[j].sample),
              },
              selectedRepresentative: vectors[i].sample.id,
              selectionReason: `semantic_similarity_${Math.round(sim * 100)}%_exceeds_threshold`,
            });
          }
        }

        if (currentCluster.length > 1) {
          semanticClustersCount++;
          if (currentCluster.length > maxClusterSize) {
            maxClusterSize = currentCluster.length;
          }
        }

        // Deterministically select single representative for cluster
        let representative = currentCluster[0];
        for (let k = 1; k < currentCluster.length; k++) {
          representative = this.selectRepresentative(representative, currentCluster[k]);
        }
        retained.push(representative);
      }

      pool = retained;
    }

    // Final source counts
    for (const sample of pool) {
      const src = sample.source || 'unknown';
      if (sourceStats[src]) {
        sourceStats[src].retained++;
      }
    }
    for (const src of Object.keys(sourceStats)) {
      sourceStats[src].removed = sourceStats[src].candidates - sourceStats[src].retained;
    }

    // Save sft/preview/dedup_review.jsonl
    fs.mkdirSync(this.previewDir, { recursive: true });
    const reviewFile = path.join(this.previewDir, 'dedup_review.jsonl');
    fs.writeFileSync(reviewFile, reviewRecords.map((r) => JSON.stringify(r)).join('\n') + '\n', 'utf-8');

    const duplicateRate = totalCandidates > 0
      ? Math.round(((exactCount + normalizedCount + semanticCount) / totalCandidates) * 10000) / 100
      : 0;

    const report: SFTDedupReport = {
      totalCandidates,
      exactDuplicates: exactCount,
      normalizedDuplicates: normalizedCount,
      semanticDuplicates: semanticCount,
      uniqueExamples: pool.length,
      duplicateRate,
      semanticClusters: semanticClustersCount,
      largestDuplicateCluster: maxClusterSize,
      sourceStats,
      crossSourceDuplicates: crossSourceCount,
    };

    return { uniqueSamples: pool, report, reviewRecords };
  }

  /**
   * Deterministically selects the higher quality representative sample between two candidates.
   */
  public selectRepresentative(a: SFTSample, b: SFTSample): SFTSample {
    const aAccepted = a.metadata?.isAccepted === true;
    const bAccepted = b.metadata?.isAccepted === true;

    if (aAccepted !== bAccepted) return aAccepted ? a : b;

    const aScore = a.metadata?.score ?? 0;
    const bScore = b.metadata?.score ?? 0;
    if (aScore !== bScore) return aScore > bScore ? a : b;

    const aAsstLen = this.getAssistantContent(a).length;
    const bAsstLen = this.getAssistantContent(b).length;
    if (aAsstLen !== bAsstLen) return aAsstLen > bAsstLen ? a : b;

    // Tie-breaker: Deterministic lexicographical comparison of ID
    return a.id.localeCompare(b.id) <= 0 ? a : b;
  }

  /**
   * Normalizes text for Stage 2 normalized deduplication.
   */
  public normalizeText(text: string): string {
    return text
      .normalize('NFKD')
      .toLowerCase()
      .replace(/[\r\n]+/g, '\n')
      .replace(/[#*`>~]+/g, '')
      .replace(/([!?.,;:])[!?.,;:]+/g, '$1')
      .replace(/[^\w\s\n]/g, '')
      .replace(/\s+/g, ' ')
      .trim();
  }

  private getUserContent(sample: SFTSample): string {
    return sample.messages.find((m) => m.role === 'user')?.content || '';
  }

  private getAssistantContent(sample: SFTSample): string {
    return sample.messages.find((m) => m.role === 'assistant')?.content || '';
  }

  /**
   * Computes Term Frequency (TF) vector over character/word n-grams for semantic comparison.
   */
  private computeTfVector(text: string): Map<string, number> {
    const clean = text.toLowerCase().replace(/[^a-z0-9_\s]/g, ' ').replace(/\s+/g, ' ').trim();
    const words = clean.split(' ').filter((w) => w.length > 1);

    const tf = new Map<string, number>();

    // 1. Word unigrams (weighted 2x)
    for (const w of words) {
      tf.set(`w_${w}`, (tf.get(`w_${w}`) || 0) + 2);
    }

    // 2. Character 4-gram shingles
    const compact = clean.replace(/\s+/g, '');
    for (let i = 0; i <= compact.length - 4; i++) {
      const shingle = `c_${compact.substring(i, i + 4)}`;
      tf.set(shingle, (tf.get(shingle) || 0) + 1);
    }

    return tf;
  }

  /**
   * Computes Cosine Similarity between two term frequency vectors.
   */
  private computeCosineSimilarity(vecA: Map<string, number>, vecB: Map<string, number>): number {
    let dotProduct = 0;
    let normA = 0;
    let normB = 0;

    for (const val of vecA.values()) {
      normA += val * val;
    }
    for (const val of vecB.values()) {
      normB += val * val;
    }

    if (normA === 0 || normB === 0) return 0;

    for (const [key, valA] of vecA.entries()) {
      const valB = vecB.get(key);
      if (valB) {
        dotProduct += valA * valB;
      }
    }

    return dotProduct / (Math.sqrt(normA) * Math.sqrt(normB));
  }

  private emptyReport(total: number): SFTDedupReport {
    return {
      totalCandidates: total,
      exactDuplicates: 0,
      normalizedDuplicates: 0,
      semanticDuplicates: 0,
      uniqueExamples: total,
      duplicateRate: 0,
      semanticClusters: 0,
      largestDuplicateCluster: 0,
      sourceStats: {},
      crossSourceDuplicates: 0,
    };
  }
}
