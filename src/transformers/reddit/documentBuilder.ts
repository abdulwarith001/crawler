import type { ExtractedRedditThread } from '../../extractors/reddit/parsers/threadParser.js';

export interface TransformedRedditDocument {
  id: string;
  source: string;
  plugin: string;
  title: string;
  subreddit: string;
  url: string;
  text: string;
  formatType: 'pretraining_natural' | 'qa_sft';
  metadata: {
    transformedAt: string;
    author: string;
    score: number;
    numComments: number;
    compositeQualityScore: number;
    substanceScore: number;
    languageFluencyScore: number;
    informationDensityScore: number;
    structureScore: number;
    socialScore: number;
    charCount: number;
    wordCount: number;
    estimatedTokens: number;
  };
}

export class RedditDocumentBuilder {
  /**
   * Preserves the authentic, natural structure of the Reddit discussion for pre-training.
   */
  public static buildNaturalDiscourse(thread: ExtractedRedditThread): TransformedRedditDocument {
    const sections: string[] = [];

    // Title
    sections.push(`# ${thread.title.trim()}`);

    // Selftext / Body
    if (thread.selftext && thread.selftext.trim()) {
      sections.push(thread.selftext.trim());
    }

    // High-quality discussion responses
    if (thread.comments && thread.comments.length > 0) {
      const commentTexts = thread.comments.map((c) => c.body.trim()).filter(Boolean).join('\n\n');
      if (commentTexts) {
        sections.push(commentTexts);
      }
    }

    const fullText = sections.join('\n\n').trim();
    const words = fullText.split(/\s+/).filter(Boolean);
    const charCount = fullText.length;
    const wordCount = words.length;
    const estimatedTokens = Math.max(1, Math.round(charCount / 4));

    return {
      id: `reddit-${thread.subreddit.toLowerCase()}-${thread.id}`,
      source: 'reddit',
      plugin: 'reddit',
      title: thread.title,
      subreddit: thread.subreddit,
      url: thread.url,
      text: fullText,
      formatType: 'pretraining_natural',
      metadata: {
        transformedAt: new Date().toISOString(),
        author: thread.author,
        score: thread.score,
        numComments: thread.numComments,
        compositeQualityScore: thread.quality.compositeScore,
        substanceScore: thread.quality.substanceScore,
        languageFluencyScore: thread.quality.languageFluencyScore,
        informationDensityScore: thread.quality.informationDensityScore,
        structureScore: thread.quality.structureScore,
        socialScore: thread.quality.socialScore,
        charCount,
        wordCount,
        estimatedTokens,
      },
    };
  }

  /**
   * Builds clean Q&A dialogue pairs for instruction-tuning / SFT.
   */
  public static buildSftDialogue(thread: ExtractedRedditThread): TransformedRedditDocument {
    const questionParts: string[] = [thread.title];
    if (thread.selftext) {
      questionParts.push(thread.selftext);
    }
    const questionText = questionParts.join('\n\n');

    let answerText = '';
    if (thread.comments && thread.comments.length > 0) {
      const topComment = thread.comments.reduce((best, cur) => (cur.score > best.score ? cur : best), thread.comments[0]);
      answerText = topComment.body;
    } else {
      answerText = thread.selftext || thread.title;
    }

    const fullText = `QUESTION:\n${questionText}\n\nANSWER:\n${answerText}`.trim();
    const words = fullText.split(/\s+/).filter(Boolean);
    const charCount = fullText.length;
    const wordCount = words.length;
    const estimatedTokens = Math.max(1, Math.round(charCount / 4));

    return {
      id: `reddit-sft-${thread.subreddit.toLowerCase()}-${thread.id}`,
      source: 'reddit',
      plugin: 'reddit',
      title: `[Q&A] ${thread.title}`,
      subreddit: thread.subreddit,
      url: thread.url,
      text: fullText,
      formatType: 'qa_sft',
      metadata: {
        transformedAt: new Date().toISOString(),
        author: thread.author,
        score: thread.score,
        numComments: thread.numComments,
        compositeQualityScore: thread.quality.compositeScore,
        substanceScore: thread.quality.substanceScore,
        languageFluencyScore: thread.quality.languageFluencyScore,
        informationDensityScore: thread.quality.informationDensityScore,
        structureScore: thread.quality.structureScore,
        socialScore: thread.quality.socialScore,
        charCount,
        wordCount,
        estimatedTokens,
      },
    };
  }
}
