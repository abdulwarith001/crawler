import { describe, it, expect, vi } from 'vitest';
import { StackClient, StackClientError } from '../../src/plugins/stackoverflow/client/stackClient.js';
import { StackConfigLoader } from '../../src/plugins/stackoverflow/config/stackConfigLoader.js';

describe('StackClient REST API Subsystem', () => {
  const configLoader = new StackConfigLoader();
  const config = configLoader.load({ tags: ['reactjs'] });

  it('should instantiate StackClient correctly', () => {
    const client = new StackClient(config);
    expect(client).toBeDefined();
  });

  it('should format questions, answers, and comments from raw Stack API response structure', async () => {
    const client = new StackClient(config);

    // Mock internal axios get call
    const mockAxiosResponse = {
      data: {
        items: [
          {
            question_id: 1001,
            title: 'How to update state in React?',
            body: '<p>Explain useState</p>',
            tags: ['reactjs', 'javascript'],
            score: 45,
            view_count: 5200,
            is_answered: true,
            accepted_answer_id: 2002,
            creation_date: 1600000000,
            owner: { user_id: 555, display_name: 'Developer' },
            answers: [
              {
                answer_id: 2002,
                question_id: 1001,
                is_accepted: true,
                score: 50,
                creation_date: 1600000500,
                body: '<p>Call setFn(val)</p>',
                owner: { user_id: 777, display_name: 'ReactExpert' },
                comments: [
                  {
                    comment_id: 3001,
                    score: 3,
                    creation_date: 1600000600,
                    body: 'Very clear explanation!',
                  },
                ],
              },
            ],
            comments: [],
            link: 'https://stackoverflow.com/questions/1001/how-to-update-state-in-react',
          },
        ],
        has_more: true,
        quota_remaining: 299,
        quota_max: 300,
      },
    };

    vi.spyOn((client as any).client, 'get').mockResolvedValueOnce(mockAxiosResponse);

    const res = await client.fetchQuestionsByTag('reactjs', 1, 10);
    expect(res.items.length).toBe(1);
    expect(res.items[0].question_id).toBe(1001);
    expect(res.items[0].answers.length).toBe(1);
    expect(res.items[0].answers[0].is_accepted).toBe(true);
    expect(res.items[0].answers[0].comments[0].body).toBe('Very clear explanation!');
    expect(res.has_more).toBe(true);
    expect(res.quota_remaining).toBe(299);
  });
});
