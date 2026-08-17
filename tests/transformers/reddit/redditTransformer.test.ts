import { describe, it, expect } from 'vitest';
import { RedditDocumentBuilder } from '../../../src/transformers/reddit/documentBuilder.js';
import type { ExtractedRedditThread } from '../../../src/extractors/reddit/parsers/threadParser.js';

describe('Reddit Document Builder & Transformer', () => {
  const sampleThread: ExtractedRedditThread = {
    id: 'deep-101',
    subreddit: 'AskScience',
    title: 'Why do neutrinos oscillate between flavor states?',
    selftext: 'Neutrino oscillation is a quantum phenomenon where neutrinos change flavors as they propagate across space.',
    author: 'quantum_physicist',
    score: 85,
    numComments: 14,
    url: 'https://reddit.com/r/AskScience/comments/deep-101',
    quality: {
      compositeScore: 0.72,
      substanceScore: 0.75,
      languageFluencyScore: 0.85,
      informationDensityScore: 0.70,
      structureScore: 0.60,
      socialScore: 0.65,
      linkDensity: 0.0,
      vocabularyDiversity: 0.65,
      passed: true,
    },
    comments: [
      {
        id: 'c-1',
        author: 'physicist_prof',
        body: 'Neutrino flavor eigenstates (electron, muon, tau) are superpositions of neutrino mass eigenstates (nu_1, nu_2, nu_3).',
        score: 120,
      },
    ],
    extractedAt: new Date().toISOString(),
  };

  it('builds authentic, natural discourse pre-training document without manufactured headers', () => {
    const doc = RedditDocumentBuilder.buildNaturalDiscourse(sampleThread);

    expect(doc.id).toBe('reddit-askscience-deep-101');
    expect(doc.source).toBe('reddit');
    expect(doc.formatType).toBe('pretraining_natural');
    expect(doc.text).toContain('TITLE:\nWhy do neutrinos oscillate between flavor states?');
    expect(doc.text).toContain('BODY:\nNeutrino oscillation is a quantum phenomenon');
    expect(doc.text).toContain('DISCUSSION:\nNeutrino flavor eigenstates');
    expect(doc.metadata.estimatedTokens).toBeGreaterThan(10);
  });

  it('builds clean Q&A dialogue document for instruction-tuning', () => {
    const dialogue = RedditDocumentBuilder.buildSftDialogue(sampleThread);

    expect(dialogue.id).toBe('reddit-sft-askscience-deep-101');
    expect(dialogue.formatType).toBe('qa_sft');
    expect(dialogue.text).toContain('QUESTION:\nWhy do neutrinos oscillate between flavor states?');
    expect(dialogue.text).toContain('ANSWER:\nNeutrino flavor eigenstates');
  });
});
