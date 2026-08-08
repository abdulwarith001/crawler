import axios, { AxiosInstance } from 'axios';
import http from 'node:http';
import https from 'node:https';
import { StackOverflowConfig } from '../config/stackConfig.js';
import { StackQuestion } from '../types/index.js';
import { FetchQuestionsResponse, IStackClient } from './stackClientInterface.js';
import { QuestionFilter } from '../filters/questionFilter.js';

export class StackClientError extends Error {
  constructor(message: string, public readonly statusCode?: number) {
    super(`[StackClient] ${message}`);
    this.name = 'StackClientError';
  }
}

/**
 * StackClient Responsibility:
 * Communicate with Stack Exchange REST API v2.3 to fetch questions, answers, comments, and metadata for a tag.
 * Handles Gzip compression, backoff signals, quota tracking, and exponential retries.
 */
export class StackClient implements IStackClient {
  private readonly client: AxiosInstance;
  private readonly baseUrl = 'https://api.stackexchange.com/2.3';
  // Stack Exchange custom filter including question body, all answers, answer bodies, comments, owner, and scores
  private readonly defaultFilter = '!.JVKLOvYtON4yuITFg325HDMLJ.k1';

  constructor(private readonly config: StackOverflowConfig) {
    const httpAgent = new http.Agent({ keepAlive: true, maxSockets: 50 });
    const httpsAgent = new https.Agent({ keepAlive: true, maxSockets: 50 });

    this.client = axios.create({
      baseURL: this.baseUrl,
      timeout: config.requestTimeoutMs,
      httpAgent,
      httpsAgent,
      headers: {
        'Accept-Encoding': 'gzip, deflate',
        'User-Agent': 'StackOverflowCollector/1.0',
      },
    });
  }

  /**
   * Fetches a paginated set of Stack Overflow questions for a given tag.
   *
   * @param tag Tag name (e.g. "reactjs")
   * @param page Page index (1-based)
   * @param pageSize Page size (max 100)
   * @param minScore Minimum question score filter
   * @param acceptedAnswersOnly Filter to questions with an accepted answer
   * @returns FetchQuestionsResponse containing questions items, has_more, quota, and backoff
   */
  public async fetchQuestionsByTag(
    tag: string,
    page: number,
    pageSize: number,
    minScore?: number,
    acceptedAnswersOnly?: boolean
  ): Promise<FetchQuestionsResponse> {
    const sortMethod = this.config.sort || 'votes';

    const params: Record<string, string | number | boolean> = {
      site: 'stackoverflow',
      tagged: tag,
      page,
      pagesize: Math.min(pageSize, 100),
      sort: sortMethod,
      order: 'desc',
      filter: this.defaultFilter,
    };

    if (sortMethod === 'votes' && minScore !== undefined && minScore > 0) {
      params.min = minScore;
    }

    if (acceptedAnswersOnly) {
      params.accepted = 'True';
    }

    if (this.config.stackExchangeKey) {
      params.key = this.config.stackExchangeKey;
    }

    let attempt = 0;
    while (attempt <= this.config.retryCount) {
      try {
        const response = await this.client.get('/questions', { params });
        const data = response.data;

        const rawItems: StackQuestion[] = (data.items || []).map((q: any) => ({
          question_id: q.question_id,
          title: q.title || '',
          body: q.body || '',
          tags: q.tags || [],
          score: q.score || 0,
          view_count: q.view_count || 0,
          is_answered: q.is_answered || false,
          accepted_answer_id: q.accepted_answer_id,
          creation_date: q.creation_date,
          last_activity_date: q.last_activity_date,
          owner: q.owner,
          answers: (q.answers || []).map((a: any) => ({
            answer_id: a.answer_id,
            question_id: a.question_id,
            is_accepted: a.is_accepted || false,
            score: a.score || 0,
            creation_date: a.creation_date,
            last_activity_date: a.last_activity_date,
            body: a.body || '',
            owner: a.owner,
            comments: (a.comments || []).map((c: any) => ({
              comment_id: c.comment_id,
              score: c.score || 0,
              creation_date: c.creation_date,
              body: c.body || '',
              owner: c.owner,
            })),
          })),
          comments: (q.comments || []).map((c: any) => ({
            comment_id: c.comment_id,
            score: c.score || 0,
            creation_date: c.creation_date,
            body: c.body || '',
            owner: c.owner,
          })),
          link: q.link || `https://stackoverflow.com/questions/${q.question_id}`,
        }));

        const items = rawItems.filter((q) =>
          QuestionFilter.isValid(q, { minScore, acceptedAnswersOnly })
        );

        if (data.backoff && typeof data.backoff === 'number') {
          await new Promise((res) => setTimeout(res, data.backoff * 1000));
        }

        return {
          items,
          has_more: Boolean(data.has_more),
          quota_remaining: data.quota_remaining ?? 300,
          quota_max: data.quota_max ?? 300,
          backoff: data.backoff,
        };
      } catch (err: any) {
        attempt++;
        if (attempt > this.config.retryCount) {
          const status = err.response?.status;
          const msg = err.response?.data?.error_message || err.message || 'Unknown network error';
          throw new StackClientError(`Failed to fetch questions for tag "${tag}": ${msg}`, status);
        }
        await new Promise((res) => setTimeout(res, Math.pow(2, attempt) * 200));
      }
    }

    throw new StackClientError(`Failed to fetch questions for tag "${tag}" after max retries.`);
  }
}
