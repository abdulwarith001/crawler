import type { RawRedditSubmission, RedditQualityBreakdown } from '../../../plugins/reddit/types/index.js';
import { RedditMarkdownCleaner } from '../cleaners/markdownCleaner.js';
import { RedditQualityScorer } from '../scoring/redditQualityScorer.js';

export interface ExtractedRedditThread {
  id: string;
  subreddit: string;
  title: string;
  selftext: string;
  author: string;
  score: number;
  numComments: number;
  url: string;
  quality: RedditQualityBreakdown;
  comments: Array<{
    id: string;
    author: string;
    body: string;
    score: number;
  }>;
  extractedAt: string;
}

export class RedditThreadParser {
  private static scorer = new RedditQualityScorer();

  public static parse(raw: RawRedditSubmission, scorer?: RedditQualityScorer): ExtractedRedditThread | null {
    if (!raw.body && !raw.title) return null;
    if (RedditMarkdownCleaner.isAutoModerator(raw.author, raw.body)) return null;

    const cleanedTitle = RedditMarkdownCleaner.clean(raw.title || '');
    const cleanedBody = RedditMarkdownCleaner.clean(raw.body || '');

    const cleanComments: Array<{ id: string; author: string; body: string; score: number }> = [];

    if (Array.isArray(raw.comments)) {
      for (const comment of raw.comments) {
        if (RedditMarkdownCleaner.isAutoModerator(comment.author, comment.body)) continue;
        const cleanedCommentBody = RedditMarkdownCleaner.clean(comment.body);
        if (cleanedCommentBody.length < 15) continue;

        cleanComments.push({
          id: comment.id,
          author: comment.author || 'reddit_user',
          body: cleanedCommentBody,
          score: comment.score ?? 0,
        });
      }
    }

    const effectiveScorer = scorer || this.scorer;
    const quality = effectiveScorer.evaluate({
      title: cleanedTitle,
      body: cleanedBody,
      score: raw.score ?? 1,
      numComments: raw.numComments ?? cleanComments.length,
      author: raw.author,
      comments: cleanComments,
    });

    if (!quality.passed) {
      return null;
    }

    return {
      id: raw.id,
      subreddit: raw.subreddit || 'general',
      title: cleanedTitle,
      selftext: cleanedBody,
      author: raw.author || 'reddit_user',
      score: raw.score ?? 1,
      numComments: raw.numComments ?? cleanComments.length,
      url: raw.url || `https://reddit.com/r/${raw.subreddit}/comments/${raw.id}`,
      quality,
      comments: cleanComments,
      extractedAt: new Date().toISOString(),
    };
  }
}
