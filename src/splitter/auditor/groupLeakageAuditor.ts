/**
 * GroupLeakageAuditor: Formal verification engine for Zero Cross-Split Group Leakage.
 * 
 * Inspects partitioned JSONL dataset files in train/, validation/, and test/,
 * performs exact set intersection analysis, computes achieved vs target token ratios,
 * and emits a verifiable group_leakage_audit.json report.
 */

import fs from 'node:fs/promises';
import { createReadStream, existsSync } from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import crypto from 'node:crypto';
import { CorpusDocument } from '../../corpus/types/index.js';
import { GroupExtractor } from '../grouping/groupExtractor.js';

export interface SourceAuditDetail {
  source: string;
  entityType: string;
  totalUniqueGroups: number;
  trainGroups: number;
  valGroups: number;
  testGroups: number;
  trainDocs: number;
  valDocs: number;
  testDocs: number;
  trainTokens: number;
  valTokens: number;
  testTokens: number;
  totalTokens: number;
  achievedRatios: { train: number; validation: number; test: number };
  leakageViolations: {
    trainValIntersectionCount: number;
    trainTestIntersectionCount: number;
    valTestIntersectionCount: number;
    sampleLeakedGroups: string[];
  };
  crossSplitLeakageDetected: boolean;
  sha256Checksums: {
    trainFile?: string;
    trainSha256?: string;
    valFile?: string;
    valSha256?: string;
    testFile?: string;
    testSha256?: string;
  };
}

export interface GroupLeakageAuditReport {
  auditVersion: string;
  auditedAt: string;
  baseDirectory: string;
  verdict: 'CERTIFIED_ZERO_CROSS_SPLIT_GROUP_LEAKAGE' | 'LEAKAGE_VIOLATIONS_DETECTED';
  summary: {
    totalSourcesEvaluated: number;
    totalUniqueGroups: number;
    totalDocuments: number;
    totalTokens: number;
    totalLeakageViolations: number;
    globalAchievedRatios: { train: number; validation: number; test: number };
  };
  intersections: {
    trainIntersectionValidation: number;
    trainIntersectionTest: number;
    validationIntersectionTest: number;
  };
  sources: Record<string, SourceAuditDetail>;
}

export class GroupLeakageAuditor {
  private static computeFileSha256(filePath: string): Promise<string> {
    return new Promise((resolve, reject) => {
      if (!existsSync(filePath)) return resolve('');
      const hash = crypto.createHash('sha256');
      const stream = createReadStream(filePath);
      stream.on('data', (chunk) => hash.update(chunk));
      stream.on('end', () => resolve(hash.digest('hex')));
      stream.on('error', reject);
    });
  }

  private static async scanSplitFile(filePath: string, sourceName: string): Promise<{
    groupKeys: Set<string>;
    docCount: number;
    tokenCount: number;
    entityType: string;
  }> {
    const groupKeys = new Set<string>();
    let docCount = 0;
    let tokenCount = 0;
    let entityType = 'unknown';

    if (!existsSync(filePath)) {
      return { groupKeys, docCount, tokenCount, entityType };
    }

    const stream = createReadStream(filePath, { encoding: 'utf-8' });
    const rl = readline.createInterface({ input: stream, crlfDelay: Infinity });

    for await (const line of rl) {
      const trimmed = line.trim();
      if (!trimmed) continue;

      docCount++;
      try {
        const doc: CorpusDocument = JSON.parse(trimmed);
        const { groupKey, entityType: eType } = GroupExtractor.extractGroup(doc, sourceName);
        groupKeys.add(groupKey);
        entityType = eType;

        const est = doc.metadata?.estimatedTokens;
        tokenCount += typeof est === 'number' && est > 0 ? est : Math.max(1, Math.round((doc.text || '').length / 4));
      } catch {
        groupKeys.add(`line_hash:${crypto.createHash('md5').update(trimmed).digest('hex')}`);
        tokenCount += Math.max(1, Math.round(trimmed.length / 4));
      }
    }

    return { groupKeys, docCount, tokenCount, entityType };
  }

  /**
   * Runs the complete group-leakage audit over a split directory.
   */
  public static async audit(splitBaseDir = 'output/split_clean'): Promise<GroupLeakageAuditReport> {
    const trainDir = path.join(splitBaseDir, 'train');
    const valDir = path.join(splitBaseDir, 'validation');
    const testDir = path.join(splitBaseDir, 'test');

    const sourceFiles = new Set<string>();
    for (const dir of [trainDir, valDir, testDir]) {
      if (existsSync(dir)) {
        const files = await fs.readdir(dir);
        files.filter((f) => f.endsWith('.jsonl')).forEach((f) => sourceFiles.add(f));
      }
    }

    const sourcesReport: Record<string, SourceAuditDetail> = {};
    let grandTotalGroups = 0;
    let grandTotalDocs = 0;
    let grandTotalTokens = 0;
    let grandTrainTokens = 0;
    let grandValTokens = 0;
    let grandTestTokens = 0;
    let totalViolations = 0;
    let totalTrainValIntersections = 0;
    let totalTrainTestIntersections = 0;
    let totalValTestIntersections = 0;

    for (const filename of Array.from(sourceFiles).sort()) {
      const sourceName = filename.replace(/\.jsonl$/i, '').toLowerCase();

      const trainPath = path.join(trainDir, filename);
      const valPath = path.join(valDir, filename);
      const testPath = path.join(testDir, filename);

      const [trainData, valData, testData] = await Promise.all([
        this.scanSplitFile(trainPath, sourceName),
        this.scanSplitFile(valPath, sourceName),
        this.scanSplitFile(testPath, sourceName),
      ]);

      const [trainSha, valSha, testSha] = await Promise.all([
        this.computeFileSha256(trainPath),
        this.computeFileSha256(valPath),
        this.computeFileSha256(testPath),
      ]);

      // Set intersection analysis
      const trainValIntersect: string[] = [];
      const trainTestIntersect: string[] = [];
      const valTestIntersect: string[] = [];

      for (const k of trainData.groupKeys) {
        if (valData.groupKeys.has(k)) trainValIntersect.push(k);
        if (testData.groupKeys.has(k)) trainTestIntersect.push(k);
      }
      for (const k of valData.groupKeys) {
        if (testData.groupKeys.has(k)) valTestIntersect.push(k);
      }

      const allUnique = new Set([...trainData.groupKeys, ...valData.groupKeys, ...testData.groupKeys]);
      const srcTokens = trainData.tokenCount + valData.tokenCount + testData.tokenCount;
      const srcDocs = trainData.docCount + valData.docCount + testData.docCount;

      const violations = trainValIntersect.length + trainTestIntersect.length + valTestIntersect.length;
      totalViolations += violations;
      totalTrainValIntersections += trainValIntersect.length;
      totalTrainTestIntersections += trainTestIntersect.length;
      totalValTestIntersections += valTestIntersect.length;

      grandTotalGroups += allUnique.size;
      grandTotalDocs += srcDocs;
      grandTotalTokens += srcTokens;
      grandTrainTokens += trainData.tokenCount;
      grandValTokens += valData.tokenCount;
      grandTestTokens += testData.tokenCount;

      const entityType = trainData.entityType !== 'unknown' ? trainData.entityType : valData.entityType;

      sourcesReport[sourceName] = {
        source: sourceName,
        entityType,
        totalUniqueGroups: allUnique.size,
        trainGroups: trainData.groupKeys.size,
        valGroups: valData.groupKeys.size,
        testGroups: testData.groupKeys.size,
        trainDocs: trainData.docCount,
        valDocs: valData.docCount,
        testDocs: testData.docCount,
        trainTokens: trainData.tokenCount,
        valTokens: valData.tokenCount,
        testTokens: testData.tokenCount,
        totalTokens: srcTokens,
        achievedRatios: {
          train: srcTokens > 0 ? Number((trainData.tokenCount / srcTokens).toFixed(6)) : 0,
          validation: srcTokens > 0 ? Number((valData.tokenCount / srcTokens).toFixed(6)) : 0,
          test: srcTokens > 0 ? Number((testData.tokenCount / srcTokens).toFixed(6)) : 0,
        },
        leakageViolations: {
          trainValIntersectionCount: trainValIntersect.length,
          trainTestIntersectionCount: trainTestIntersect.length,
          valTestIntersectionCount: valTestIntersect.length,
          sampleLeakedGroups: [...trainValIntersect, ...trainTestIntersect, ...valTestIntersect].slice(0, 10),
        },
        crossSplitLeakageDetected: violations > 0,
        sha256Checksums: {
          trainFile: existsSync(trainPath) ? path.relative(process.cwd(), trainPath) : undefined,
          trainSha256: trainSha || undefined,
          valFile: existsSync(valPath) ? path.relative(process.cwd(), valPath) : undefined,
          valSha256: valSha || undefined,
          testFile: existsSync(testPath) ? path.relative(process.cwd(), testPath) : undefined,
          testSha256: testSha || undefined,
        },
      };
    }

    const report: GroupLeakageAuditReport = {
      auditVersion: '2.0',
      auditedAt: new Date().toISOString(),
      baseDirectory: splitBaseDir,
      verdict: totalViolations === 0 ? 'CERTIFIED_ZERO_CROSS_SPLIT_GROUP_LEAKAGE' : 'LEAKAGE_VIOLATIONS_DETECTED',
      summary: {
        totalSourcesEvaluated: Object.keys(sourcesReport).length,
        totalUniqueGroups: grandTotalGroups,
        totalDocuments: grandTotalDocs,
        totalTokens: grandTotalTokens,
        totalLeakageViolations: totalViolations,
        globalAchievedRatios: {
          train: grandTotalTokens > 0 ? Number((grandTrainTokens / grandTotalTokens).toFixed(6)) : 0,
          validation: grandTotalTokens > 0 ? Number((grandValTokens / grandTotalTokens).toFixed(6)) : 0,
          test: grandTotalTokens > 0 ? Number((grandTestTokens / grandTotalTokens).toFixed(6)) : 0,
        },
      },
      intersections: {
        trainIntersectionValidation: totalTrainValIntersections,
        trainIntersectionTest: totalTrainTestIntersections,
        validationIntersectionTest: totalValTestIntersections,
      },
      sources: sourcesReport,
    };

    const outPath = path.join(splitBaseDir, 'group_leakage_audit.json');
    await fs.mkdir(splitBaseDir, { recursive: true });
    await fs.writeFile(outPath, JSON.stringify(report, null, 2), 'utf-8');

    return report;
  }
}
