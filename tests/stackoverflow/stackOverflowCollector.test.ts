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
      fetchQuestionsByTag: vi.fn().mockImplementation(async (tag: string) => {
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
});
