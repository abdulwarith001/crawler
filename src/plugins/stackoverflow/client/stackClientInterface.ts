import { StackQuestion } from '../types/index.js';

export interface FetchQuestionsResponse {
  items: StackQuestion[];
  has_more: boolean;
  quota_remaining: number;
  quota_max: number;
  backoff?: number;
}

/**
 * Interface contract for Stack Exchange REST API Client.
 */
export interface IStackClient {
  fetchQuestionsByTag(
    tag: string,
    page: number,
    pageSize: number,
    minScore?: number,
    acceptedAnswersOnly?: boolean
  ): Promise<FetchQuestionsResponse>;
}
