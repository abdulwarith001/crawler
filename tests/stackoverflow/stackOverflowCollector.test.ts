import { describe, it, expect, vi } from 'vitest';
import { StackOverflowCollector } from '../../src/plugins/stackoverflow/stackOverflowCollector.js';
import { IStackClient } from '../../src/plugins/stackoverflow/client/stackClientInterface.js';
import { ITagCache } from '../../src/plugins/stackoverflow/cache/cacheInterface.js';
import { StackStorage } from '../../src/plugins/stackoverflow/storage/stackStorage.js';
import { StackConfigLoader } from '../../src/plugins/stackoverflow/config/stackConfigLoader.js';

describe('StackOverflowCollector Master Orchestrator', () => {
  const configLoader = new StackConfigLoader();

  it('should orchestrate tag collection and format output logs correctly', async () => {
    const mockClient: IStackClient = {
      fetchQuestionsByTag: vi.fn().mockImplementation(async (tag: string, page: number) => {
        if (page > 1) {
          return { items: [], has_more: false, quota_remaining: 295, quota_max: 300 };
        }
        return {
          items: [
            {
              question_id: 100,
              title: `Question for tag ${tag}`,
              body: '<p>Body content</p>',
              tags: [tag],
              score: 10,
              view_count: 100,
              is_answered: true,
              creation_date: 1600000000,
              answers: [
                {
                  answer_id: 200,
                  question_id: 100,
                  is_accepted: true,
                  score: 5,
                  creation_date: 1600000100,
                  body: '<p>Accepted Answer</p>',
                  comments: [],
                },
              ],
              comments: [],
              link: `https://stackoverflow.com/questions/100`,
            },
          ],
          has_more: false,
          quota_remaining: 295,
          quota_max: 300,
        };
      }),
    };

    const mockCache: ITagCache = {
      getCheckpoint: vi.fn().mockResolvedValue(null),
      saveCheckpoint: vi.fn().mockResolvedValue(undefined),
      clearCheckpoint: vi.fn().mockResolvedValue(undefined),
    };

    const testOutputDir = 'output/test_stackoverflow_orchestrator';
    const config = configLoader.load({
      tags: ['reactjs'],
      maxQuestions: 5,
      outputDir: testOutputDir,
    });

    const storage = new StackStorage(config);
    const collector = new StackOverflowCollector(mockClient, mockCache, storage);

    const logs: string[] = [];
    const datasets = await collector.collect(
      {
        tags: ['reactjs'],
        maxQuestions: 5,
        outputDir: testOutputDir,
        requestDelayMs: 0,
      },
      (msg) => logs.push(msg)
    );

    expect(datasets.length).toBe(1);
    expect(datasets[0].tag).toBe('reactjs');
    expect(datasets[0].totalQuestions).toBe(1);

    const fullLog = logs.join('\n');
    expect(fullLog).toContain('Starting Stack Overflow Collector');
    expect(fullLog).toContain('Collecting tag:\nreactjs');
    expect(fullLog).toContain('Collected:\n1 questions');
    expect(fullLog).toContain('Saved:\noutput/test_stackoverflow_orchestrator/reactjs.json');
  });

  it('should automatically complement incomplete tag datasets', async () => {
    const testOutputDir = 'output/test_stackoverflow_complement';
    const config = configLoader.load({
      tags: ['flutter'],
      maxQuestions: 3,
      outputDir: testOutputDir,
    });

    const storage = new StackStorage(config);
    // Seed initial dataset with 1 question
    await storage.saveDataset({
      tag: 'flutter',
      collectedAt: new Date().toISOString(),
      fetchedAt: new Date().toISOString(),
      totalQuestions: 1,
      questions: [
        {
          question_id: 1,
          title: 'Initial question',
          body: '<p>Q1</p>',
          tags: ['flutter'],
          score: 10,
          view_count: 100,
          is_answered: true,
          creation_date: 1600000000,
          answers: [],
          comments: [],
          link: 'https://stackoverflow.com/questions/1',
        },
      ],
    });

    let fetchPageCalled = 0;
    const mockClient: IStackClient = {
      fetchQuestionsByTag: vi.fn().mockImplementation(async (tag: string, page: number) => {
        fetchPageCalled++;
        if (fetchPageCalled > 1) {
          return { items: [], has_more: false, quota_remaining: 9990, quota_max: 10000 };
        }
        return {
          items: [
            {
              question_id: 2,
              title: 'Second question',
              body: '<p>Q2</p>',
              tags: ['flutter'],
              score: 10,
              view_count: 100,
              is_answered: true,
              creation_date: 1600000000,
              answers: [
                {
                  answer_id: 202,
                  question_id: 2,
                  is_accepted: true,
                  score: 5,
                  creation_date: 1600000100,
                  body: '<p>A2</p>',
                  comments: [],
                },
              ],
              comments: [],
              link: 'https://stackoverflow.com/questions/2',
            },
            {
              question_id: 3,
              title: 'Third question',
              body: '<p>Q3</p>',
              tags: ['flutter'],
              score: 10,
              view_count: 100,
              is_answered: true,
              creation_date: 1600000000,
              answers: [
                {
                  answer_id: 203,
                  question_id: 3,
                  is_accepted: true,
                  score: 5,
                  creation_date: 1600000100,
                  body: '<p>A3</p>',
                  comments: [],
                },
              ],
              comments: [],
              link: 'https://stackoverflow.com/questions/3',
            },
          ],
          has_more: false,
          quota_remaining: 9990,
          quota_max: 10000,
        };
      }),
    };

    const mockCache: ITagCache = {
      getCheckpoint: vi.fn().mockResolvedValue(null),
      saveCheckpoint: vi.fn().mockResolvedValue(undefined),
      clearCheckpoint: vi.fn().mockResolvedValue(undefined),
    };

    const collector = new StackOverflowCollector(mockClient, mockCache, storage);
    const logs: string[] = [];
    const datasets = await collector.collect(
      {
        tags: ['flutter'],
        maxQuestions: 3,
        outputDir: testOutputDir,
        fresh: false,
        requestDelayMs: 0,
      },
      (msg) => logs.push(msg)
    );

    expect(datasets.length).toBe(1);
    expect(datasets[0].tag).toBe('flutter');
    expect(datasets[0].totalQuestions).toBe(3); // 1 previous + 2 new = 3!
    expect(logs.some((l) => l.includes('[Complement Mode]'))).toBe(true);

    const fs = await import('node:fs/promises');
    await fs.rm(testOutputDir, { recursive: true, force: true });
  });
});
