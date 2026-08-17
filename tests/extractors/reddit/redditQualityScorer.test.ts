import { describe, it, expect } from 'vitest';
import { RedditQualityScorer } from '../../../src/extractors/reddit/scoring/redditQualityScorer.js';
import { RedditThreadParser } from '../../../src/extractors/reddit/parsers/threadParser.js';

describe('Reddit Multi-Dimensional Quality Scorer', () => {
  const scorer = new RedditQualityScorer({ minCompositeQualityScore: 0.50 });

  it('rewards high-substance technical questions over low-effort viral posts', () => {
    // 1. High-substance technical question with detailed explanation (score 8)
    const deepPost = {
      title: 'How does FlashAttention-2 optimize memory throughput on NVIDIA Hopper architectures?',
      body: 'I am reading the FlashAttention-2 paper and trying to understand how the forward pass partitions the Q, K, and V matrices across the GPU shared memory tiles.\n\nSpecifically, the online softmax rescaling technique appears to eliminate HBM writes by maintaining a running max and sum in SRAM registers. Does anyone have intuition on the thread block layout and warp specialization used here?',
      score: 8,
      numComments: 47,
      author: 'ai_researcher',
    };

    const deepResult = scorer.evaluate(deepPost);
    expect(deepResult.passed).toBe(true);
    expect(deepResult.substanceScore).toBeGreaterThan(0.5);
    expect(deepResult.languageFluencyScore).toBeGreaterThan(0.6);
    expect(deepResult.compositeScore).toBeGreaterThanOrEqual(0.50);

    // 2. Low-effort viral post (score 500, 3 comments, 40 chars)
    const viralPost = {
      title: 'Look at this funny meme',
      body: 'Haha so true!',
      score: 500,
      numComments: 3,
      author: 'meme_poster',
    };

    const viralResult = scorer.evaluate(viralPost);
    expect(viralResult.passed).toBe(false);
  });

  it('rejects bot and AutoModerator content', () => {
    const botPost = {
      title: 'Monthly Discussion Thread',
      body: 'I am a bot, and this action was performed automatically. Please contact the moderators.',
      score: 50,
      author: 'AutoModerator',
    };

    const result = scorer.evaluate(botPost);
    expect(result.passed).toBe(false);
    expect(result.rejectReason).toContain('Bot');
  });

  it('parses valid thread and attaches quality metrics', () => {
    const thread = RedditThreadParser.parse({
      id: 'ml-101',
      subreddit: 'MachineLearning',
      title: 'How do Diffusion Models optimize the variational lower bound objective?',
      body: 'Diffusion models optimize the variational lower bound by predicting noise at each timestep t.\n\nThe simplified objective reduces to mean squared error between the added Gaussian noise and the network prediction algorithm, proving optimal convergence across large image datasets.',
      score: 35,
      numComments: 12,
      collectedAt: new Date().toISOString(),
    });

    expect(thread).not.toBeNull();
    expect(thread?.quality.passed).toBe(true);
    expect(thread?.quality.compositeScore).toBeGreaterThanOrEqual(0.50);
  });
});
