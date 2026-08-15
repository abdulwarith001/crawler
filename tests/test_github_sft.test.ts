import { describe, it, expect } from 'vitest';
import { GitHubIssueClassifier } from '../src/plugins/github/sft/githubClassifier.js';
import { GitHubScorer } from '../src/plugins/github/sft/githubScorer.js';
import { GitHubConversationExtractor } from '../src/plugins/github/sft/githubConversationExtractor.js';
import { SFTSample } from '../src/sft/types.js';

describe('GitHub SFT Classifier & Quality Pipeline Tests', () => {
  const classifier = new GitHubIssueClassifier();
  const scorer = new GitHubScorer();
  const extractor = new GitHubConversationExtractor();

  // --- MUST ACCEPT TEST CASES ---

  it('ACCEPT 1: Bug report + maintainer diagnosis', () => {
    const title = 'TypeError: Cannot read property map of undefined in render';
    const body = 'When passing an empty array prop to Component, render fails with TypeError: Cannot read property map of undefined.';
    const classRes = classifier.classify(title, body, ['bug']);
    expect(classRes.isAllowed).toBe(true);

    const comments = [{ id: 101, body: 'This occurs because props.data is not defaulted to an empty array. Pass data={[]} or defaultProps.', reactions: { '+1': 5 } }];
    const sample = extractor.extractSample({ id: 1, number: 10, title, body, html_url: '', created_at: '' }, comments, 'test/repo', [classRes.category]);
    expect(sample).not.toBeNull();

    const scoreRes = scorer.scoreSample(sample!, classRes.category);
    expect(scoreRes.isQualified).toBe(true);
  });

  it('ACCEPT 2: Configuration problem + technical solution', () => {
    const title = 'Configuration failed: invalid webpack target setting';
    const body = 'My build fails with invalid target webpack configuration setting when upgrading to v5.';
    const classRes = classifier.classify(title, body, ['config']);
    expect(classRes.isAllowed).toBe(true);

    const comments = [{ id: 102, body: 'In Webpack 5, target: "web" should be specified inside webpack.config.js under target option.', reactions: { '+1': 3 } }];
    const sample = extractor.extractSample({ id: 2, number: 20, title, body, html_url: '', created_at: '' }, comments, 'test/repo', [classRes.category]);
    expect(sample).not.toBeNull();
    expect(scorer.scoreSample(sample!, classRes.category).isQualified).toBe(true);
  });

  it('ACCEPT 3: Deployment issue + explanation', () => {
    const title = 'Docker deployment fails with connection refused on port 8080';
    const body = 'Unable to connect to application running inside docker container on port 8080.';
    const classRes = classifier.classify(title, body, ['deployment']);
    expect(classRes.isAllowed).toBe(true);

    const comments = [{ id: 103, body: 'Make sure your app binds to 0.0.0.0 instead of 127.0.0.1 inside the dockerfile.', reactions: { '+1': 4 } }];
    const sample = extractor.extractSample({ id: 3, number: 30, title, body, html_url: '', created_at: '' }, comments, 'test/repo', [classRes.category]);
    expect(sample).not.toBeNull();
    expect(scorer.scoreSample(sample!, classRes.category).isQualified).toBe(true);
  });

  it('ACCEPT 4: API question + technical answer', () => {
    const title = 'How to use useEffect cleanup function for WebSockets';
    const body = 'How do I properly close a WebSocket connection inside useEffect cleanup function?';
    const classRes = classifier.classify(title, body);
    expect(classRes.isAllowed).toBe(true);

    const comments = [{ id: 104, body: 'Return a callback function from useEffect: `return () => socket.close();`.', reactions: { '+1': 10 } }];
    const sample = extractor.extractSample({ id: 4, number: 40, title, body, html_url: '', created_at: '' }, comments, 'test/repo', [classRes.category]);
    expect(sample).not.toBeNull();
    expect(scorer.scoreSample(sample!, classRes.category).isQualified).toBe(true);
  });

  it('ACCEPT 5: Multi-turn debugging conversation', () => {
    const title = 'Application crashes on startup with ECONNREFUSED';
    const body = 'When running `npm start`, app crashes with ECONNREFUSED 127.0.0.1:5432.';
    const classRes = classifier.classify(title, body, ['bug']);
    expect(classRes.isAllowed).toBe(true);

    const comments = [
      { id: 201, body: 'What version of PostgreSQL is running locally on port 5432?', user: { login: 'maintainer' } },
      { id: 202, body: 'PostgreSQL version 14.', user: { login: 'author' } },
      { id: 203, body: 'Postgres 14 requires host 127.0.0.1 in pg_hba.conf. Update listen_addresses="*".', user: { login: 'maintainer' }, reactions: { '+1': 5 } },
    ];
    const sample = extractor.extractSample({ id: 5, number: 50, title, body, html_url: '', created_at: '', user: { login: 'author' } }, comments, 'test/repo', [classRes.category]);
    expect(sample).not.toBeNull();
    expect(sample!.messages.length).toBeGreaterThanOrEqual(4);
    expect(scorer.scoreSample(sample!, classRes.category).isQualified).toBe(true);
  });

  it('ACCEPT 6: Issue where maintainer asks useful clarification question', () => {
    const title = 'Build error on node v18';
    const body = 'Running build fails with ERR_OSSL_EVP_UNSUPPORTED on node 18.';
    const classRes = classifier.classify(title, body);
    expect(classRes.isAllowed).toBe(true);

    const comments = [{ id: 106, body: 'Node 18 uses OpenSSL 3. Set NODE_OPTIONS=--openssl-legacy-provider or upgrade webpack.', reactions: { '+1': 6 } }];
    const sample = extractor.extractSample({ id: 6, number: 60, title, body, html_url: '', created_at: '' }, comments, 'test/repo', [classRes.category]);
    expect(sample).not.toBeNull();
    expect(scorer.scoreSample(sample!, classRes.category).isQualified).toBe(true);
  });

  it('ACCEPT 7: Issue with useful workaround', () => {
    const title = 'Memory leak in event listener registration';
    const body = 'Memory increases indefinitely when creating components rapidly due to unremoved event listener.';
    const classRes = classifier.classify(title, body, ['performance']);
    expect(classRes.isAllowed).toBe(true);

    const comments = [{ id: 107, body: 'As a workaround until v2.1 fix, call `component.destroy()` in componentWillUnmount.', reactions: { '+1': 8 } }];
    const sample = extractor.extractSample({ id: 7, number: 70, title, body, html_url: '', created_at: '' }, comments, 'test/repo', [classRes.category]);
    expect(sample).not.toBeNull();
    expect(scorer.scoreSample(sample!, classRes.category).isQualified).toBe(true);
  });

  // --- MUST REJECT TEST CASES ---

  it('REJECT 1: Release announcement ("React 16 RC")', () => {
    const title = 'React 16 RC';
    const body = 'The third React 16 RC is now available for public testing. Installation instructions: yarn add react@next';
    const classRes = classifier.classify(title, body);
    expect(classRes.isAllowed).toBe(false);
    expect(classRes.rejectionReason).toBe('release_post');
  });

  it('REJECT 2: Thank-you post ("Facebook Engineers - Thank You For 2017")', () => {
    const title = 'Facebook Engineers - Thank You For 2017';
    const body = 'To all the Facebook Engineers working on open source, we just wanted to take a moment to thank you for all your hard work in 2017.';
    const classRes = classifier.classify(title, body);
    expect(classRes.isAllowed).toBe(false);
    expect(classRes.rejectionReason).toBe('community_announcement');
  });

  it('REJECT 3: Social discussion / appreciation thread', () => {
    const title = 'Happy New Year to the maintainers!';
    const body = 'Thanks for all your great work this year! Happy New Year!';
    const classRes = classifier.classify(title, body);
    expect(classRes.isAllowed).toBe(false);
    expect(classRes.rejectionReason).toBe('community_announcement');
  });

  it('REJECT 4: Bot-generated dependabot PR', () => {
    const title = 'Bump lodash from 4.17.15 to 4.17.21';
    const body = 'Bumps lodash from 4.17.15 to 4.17.21. Release notes...';
    const classRes = classifier.classify(title, body, [], 'dependabot[bot]');
    expect(classRes.isAllowed).toBe(false);
    expect(classRes.rejectionReason).toBe('bot');
  });

  it('REJECT 5: Empty issue', () => {
    const title = 'Short title';
    const body = 'Short';
    const classRes = classifier.classify(title, body);
    expect(classRes.isAllowed).toBe(false);
    expect(classRes.rejectionReason).toBe('no_technical_problem');
  });

  it('REJECT 6: "Same here" / "+1" comment thread', () => {
    const title = 'Unexpected error on click';
    const body = 'Application throws unexpected error on click';
    const classRes = classifier.classify(title, body, ['bug']);
    const comments = [{ id: 501, body: '+1' }, { id: 502, body: 'Same here' }];
    const sample = extractor.extractSample({ id: 8, number: 80, title, body, html_url: '', created_at: '' }, comments, 'test/repo', [classRes.category]);
    const scoreRes = scorer.scoreSample(sample || ({ messages: [{ role: 'user', content: body }, { role: 'assistant', content: '+1' }] } as any), classRes.category);
    expect(scoreRes.isQualified).toBe(false);
    expect(scoreRes.rejectionReason).toBe('acknowledgement_only');
  });

  it('REJECT 7: Comment containing only a link', () => {
    const sample: SFTSample = {
      id: 'test_link',
      source: 'github',
      messages: [
        { role: 'user', content: 'How to fix bug in code?' },
        { role: 'assistant', content: 'https://example.com/link-only-answer' },
      ],
    };
    const scoreRes = scorer.scoreSample(sample, 'bug_report');
    expect(scoreRes.isQualified).toBe(false);
    expect(scoreRes.rejectionReason).toBe('link_only_answer');
  });

  it('REJECT 8: Comment saying "fixed" without explanation', () => {
    const sample: SFTSample = {
      id: 'test_fixed',
      source: 'github',
      messages: [
        { role: 'user', content: 'TypeError in component' },
        { role: 'assistant', content: 'Fixed.' },
      ],
    };
    const scoreRes = scorer.scoreSample(sample, 'bug_report');
    expect(scoreRes.isQualified).toBe(false);
    expect(scoreRes.rejectionReason).toBe('acknowledgement_only');
  });

  it('REJECT 9: Feature announcement with no technical discussion', () => {
    const title = 'Announcement: New website design live';
    const body = 'Check out our new website design!';
    const classRes = classifier.classify(title, body);
    expect(classRes.isAllowed).toBe(false);
    expect(classRes.rejectionReason).toBe('announcement');
  });

  it('REJECT 10: Issue with no technical response', () => {
    const title = 'Question about build';
    const body = 'Build fails with mysterious error.';
    const classRes = classifier.classify(title, body);
    const sample = extractor.extractSample({ id: 9, number: 90, title, body, html_url: '', created_at: '' }, [], 'test/repo', [classRes.category]);
    expect(sample).toBeNull();
  });
});
