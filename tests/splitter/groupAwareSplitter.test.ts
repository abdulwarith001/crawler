import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import { GroupExtractor } from '../../src/splitter/grouping/groupExtractor.js';
import { extractCommonCrawlGroupKey } from '../../src/splitter/grouping/commonCrawlClassifier.js';
import { WeightedGroupAllocator } from '../../src/splitter/allocator/weightedGroupAllocator.js';
import { GroupLeakageAuditor } from '../../src/splitter/auditor/groupLeakageAuditor.js';
import { DatasetSplitter } from '../../src/splitter/datasetSplitter.js';
import { CorpusDocument } from '../../src/corpus/types/index.js';

describe('Group-Aware Leakage-Safe Splitter Subsystem', () => {
  const testOutputDir = 'output/test_split_clean';

  beforeEach(async () => {
    await fs.rm(testOutputDir, { recursive: true, force: true });
  });

  afterEach(async () => {
    await fs.rm(testOutputDir, { recursive: true, force: true });
  });

  describe('1. GroupExtractor Canonical Key Resolution', () => {
    it('groups GitHub documents strictly by repository', () => {
      const doc1: CorpusDocument = {
        id: 'gh-1',
        source: 'github',
        text: 'console.log("hello")',
        metadata: { repository: 'facebook/react', path: 'src/index.js', estimatedTokens: 100 },
      };
      const doc2: CorpusDocument = {
        id: 'gh-2',
        source: 'github',
        text: 'console.log("world")',
        metadata: { repository: 'facebook/react', path: 'src/dom.js', estimatedTokens: 200 },
      };
      const res1 = GroupExtractor.extractGroup(doc1);
      const res2 = GroupExtractor.extractGroup(doc2);

      expect(res1.groupKey).toBe('github:repo:facebook/react');
      expect(res2.groupKey).toBe('github:repo:facebook/react');
      expect(res1.groupKey).toBe(res2.groupKey);
      expect(res1.entityType).toBe('repository');
    });

    it('groups Books by bundleId or title', () => {
      const doc1: CorpusDocument = {
        id: 'book-ch1',
        source: 'books',
        title: 'Structure and Interpretation of Computer Programs',
        text: 'Chapter 1...',
        metadata: { bundleInfo: { bundleId: 'sicp-mit', masterTitle: 'SICP' }, estimatedTokens: 500 },
      };
      const doc2: CorpusDocument = {
        id: 'book-ch2',
        source: 'books',
        title: 'Structure and Interpretation of Computer Programs',
        text: 'Chapter 2...',
        metadata: { bundleInfo: { bundleId: 'sicp-mit', masterTitle: 'SICP' }, estimatedTokens: 600 },
      };
      const res1 = GroupExtractor.extractGroup(doc1);
      const res2 = GroupExtractor.extractGroup(doc2);

      expect(res1.groupKey).toBe('books:work:sicp-mit');
      expect(res2.groupKey).toBe('books:work:sicp-mit');
      expect(res1.groupKey).toBe(res2.groupKey);
    });

    it('groups Stack Overflow answers with the parent questionId', () => {
      const doc1: CorpusDocument = {
        id: 'so-q-101',
        source: 'stackoverflow',
        text: 'How do I invert a binary tree?',
        metadata: { questionId: 101, estimatedTokens: 150 },
      };
      const doc2: CorpusDocument = {
        id: 'so-a-101',
        source: 'stackoverflow',
        text: 'Here is the Python solution...',
        metadata: { questionId: 101, estimatedTokens: 250 },
      };
      expect(GroupExtractor.extractGroup(doc1).groupKey).toBe('so:question:101');
      expect(GroupExtractor.extractGroup(doc2).groupKey).toBe('so:question:101');
    });

    it('groups DevDocs by technology and family subpath', () => {
      const doc1: CorpusDocument = {
        id: 'devdocs-rust-1',
        source: 'devdocs',
        text: 'std::vec::Vec docs',
        metadata: { technology: 'rust', path: 'std/vec.html', estimatedTokens: 300 },
      };
      const doc2: CorpusDocument = {
        id: 'devdocs-rust-2',
        source: 'devdocs',
        text: 'std::sync::Arc docs',
        metadata: { technology: 'rust', path: 'std/sync.html', estimatedTokens: 400 },
      };
      expect(GroupExtractor.extractGroup(doc1).groupKey).toBe('devdocs:family:rust/std');
      expect(GroupExtractor.extractGroup(doc2).groupKey).toBe('devdocs:family:rust/std');
    });
  });

  describe('2. CommonCrawl Two-Tier Classifier', () => {
    it('differentiates multi-tenant author paths on medium.com and github.io', () => {
      const key1 = extractCommonCrawlGroupKey('https://medium.com/@johndoe/deep-learning-notes', 'doc-1');
      const key2 = extractCommonCrawlGroupKey('https://medium.com/@johndoe/transformer-math', 'doc-2');
      const key3 = extractCommonCrawlGroupKey('https://medium.com/@janedoe/rust-concurrency', 'doc-3');

      expect(key1).toBe('cc:platform:medium.com/@johndoe');
      expect(key2).toBe('cc:platform:medium.com/@johndoe');
      expect(key3).toBe('cc:platform:medium.com/@janedoe');
      expect(key1).toBe(key2);
      expect(key1).not.toBe(key3);

      const ghKey1 = extractCommonCrawlGroupKey('https://alice.github.io/fast-ai/intro', 'doc-4');
      const ghKey2 = extractCommonCrawlGroupKey('https://alice.github.io/fast-ai/chapter1', 'doc-5');
      expect(ghKey1).toBe('cc:platform:alice.github.io/fast-ai');
      expect(ghKey2).toBe('cc:platform:alice.github.io/fast-ai');
    });

    it('groups dedicated engineering blogs by domain and section', () => {
      const key1 = extractCommonCrawlGroupKey('https://engineering.fb.com/data-infrastructure/rocksdb-v8/', 'doc-6');
      const key2 = extractCommonCrawlGroupKey('https://engineering.fb.com/data-infrastructure/presto-engine/', 'doc-7');
      expect(key1).toBe('cc:domain:engineering.fb.com/data-infrastructure');
      expect(key2).toBe('cc:domain:engineering.fb.com/data-infrastructure');
    });
  });

  describe('3. WeightedGroupAllocator Heuristic Multi-Way Optimization', () => {
    it('partitions heavy-tailed groups into target ratio allocations with local 2-opt refinement', () => {
      const groups = [
        { groupKey: 'repo:big-framework', tokenWeight: 50000, docCount: 50 },
        { groupKey: 'repo:small-1', tokenWeight: 5000, docCount: 5 },
        { groupKey: 'repo:small-2', tokenWeight: 4000, docCount: 4 },
        { groupKey: 'repo:small-3', tokenWeight: 3000, docCount: 3 },
        { groupKey: 'repo:small-4', tokenWeight: 2000, docCount: 2 },
        { groupKey: 'repo:small-5', tokenWeight: 1500, docCount: 2 },
        { groupKey: 'repo:small-6', tokenWeight: 1200, docCount: 1 },
        { groupKey: 'repo:small-7', tokenWeight: 1000, docCount: 1 },
      ];

      const allocator = new WeightedGroupAllocator({
        objective: 'normalized_squared_error',
        seed: 42,
        maxSwapCandidates: 50,
        maxRefinementIterations: 10,
      });

      const res = allocator.allocate(groups, { train: 0.80, validation: 0.10, test: 0.10 });

      expect(res.groupAssignments.size).toBe(groups.length);
      expect(res.achievedTokens.train + res.achievedTokens.validation + res.achievedTokens.test).toBe(res.totalTokens);
      expect(res.achievedGroupCounts.train + res.achievedGroupCounts.validation + res.achievedGroupCounts.test).toBe(groups.length);
      expect(res.finalObjectiveLoss).toBeGreaterThanOrEqual(0);
      expect(typeof res.achievedRatios.train).toBe('number');
      expect(typeof res.ratioDeltas.train).toBe('number');
    });
  });

  describe('4. End-to-End DatasetSplitter & GroupLeakageAuditor', () => {
    it('splits synthetic multi-doc repositories with zero cross-split leakage', async () => {
      const inputDir = path.join(testOutputDir, 'input');
      await fs.mkdir(inputDir, { recursive: true });

      // Create synthetic multi-file GitHub documents
      const docs: CorpusDocument[] = [
        // Repo A (3 files)
        { id: 'gh:repoA:file1', source: 'github', text: 'code 1', metadata: { repository: 'org/repoA', estimatedTokens: 1000 } },
        { id: 'gh:repoA:file2', source: 'github', text: 'code 2', metadata: { repository: 'org/repoA', estimatedTokens: 1000 } },
        { id: 'gh:repoA:file3', source: 'github', text: 'code 3', metadata: { repository: 'org/repoA', estimatedTokens: 1000 } },
        // Repo B (2 files)
        { id: 'gh:repoB:file1', source: 'github', text: 'code 4', metadata: { repository: 'org/repoB', estimatedTokens: 2000 } },
        { id: 'gh:repoB:file2', source: 'github', text: 'code 5', metadata: { repository: 'org/repoB', estimatedTokens: 2000 } },
        // Repo C (4 files)
        { id: 'gh:repoC:file1', source: 'github', text: 'code 6', metadata: { repository: 'org/repoC', estimatedTokens: 500 } },
        { id: 'gh:repoC:file2', source: 'github', text: 'code 7', metadata: { repository: 'org/repoC', estimatedTokens: 500 } },
        { id: 'gh:repoC:file3', source: 'github', text: 'code 8', metadata: { repository: 'org/repoC', estimatedTokens: 500 } },
        { id: 'gh:repoC:file4', source: 'github', text: 'code 9', metadata: { repository: 'org/repoC', estimatedTokens: 500 } },
        // Repo D (1 file)
        { id: 'gh:repoD:file1', source: 'github', text: 'code 10', metadata: { repository: 'org/repoD', estimatedTokens: 1000 } },
        // Repo E (1 file)
        { id: 'gh:repoE:file1', source: 'github', text: 'code 11', metadata: { repository: 'org/repoE', estimatedTokens: 1000 } },
      ];

      const inputFilePath = path.join(inputDir, 'github.jsonl');
      await fs.writeFile(inputFilePath, docs.map((d) => JSON.stringify(d)).join('\n') + '\n', 'utf-8');

      const splitter = new DatasetSplitter();
      const { manifest } = await splitter.splitCorpus({
        inputDir,
        outputDir: testOutputDir,
        trainRatio: 0.70,
        validationRatio: 0.15,
        testRatio: 0.15,
        seed: 42,
        groupingEnabled: true,
        allocationObjective: 'normalized_squared_error',
      });

      expect(manifest.totalDocumentCount).toBe(docs.length);
      expect(manifest.totalUniqueGroups).toBe(5); // RepoA, RepoB, RepoC, RepoD, RepoE

      // Run formal audit
      const audit = await GroupLeakageAuditor.audit(testOutputDir);
      expect(audit.verdict).toBe('CERTIFIED_ZERO_CROSS_SPLIT_GROUP_LEAKAGE');
      expect(audit.summary.totalLeakageViolations).toBe(0);
      expect(audit.intersections.trainIntersectionValidation).toBe(0);
      expect(audit.intersections.trainIntersectionTest).toBe(0);
      expect(audit.intersections.validationIntersectionTest).toBe(0);

      // Verify that all 3 files of RepoA are strictly in the same split file
      const trainContent = await fs.readFile(path.join(testOutputDir, 'train', 'github.jsonl'), 'utf-8').catch(() => '');
      const valContent = await fs.readFile(path.join(testOutputDir, 'validation', 'github.jsonl'), 'utf-8').catch(() => '');
      const testContent = await fs.readFile(path.join(testOutputDir, 'test', 'github.jsonl'), 'utf-8').catch(() => '');

      const repoACountTrain = (trainContent.match(/org\/repoA/g) || []).length;
      const repoACountVal = (valContent.match(/org\/repoA/g) || []).length;
      const repoACountTest = (testContent.match(/org\/repoA/g) || []).length;

      // All 3 files of repoA must be in exactly one split, and 0 in the other two
      const counts = [repoACountTrain, repoACountVal, repoACountTest];
      expect(counts.filter((c) => c === 3).length).toBe(1);
      expect(counts.filter((c) => c === 0).length).toBe(2);
    });
  });
});
