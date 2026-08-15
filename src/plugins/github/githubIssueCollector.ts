import fs from 'node:fs';
import path from 'node:path';
import { GitHubClient } from './client/githubClient.js';
import { CollectorConfigSchema, CollectorConfig } from './config/collectorConfig.js';
import { GitHubIssueClassifier } from './sft/githubClassifier.js';
import { GitHubScorer } from './sft/githubScorer.js';
import { GitHubConversationExtractor } from './sft/githubConversationExtractor.js';
import { SFTSample } from '../../sft/types.js';

export interface GitHubIssueCollectorOptions {
  repositories?: string[];
  contentTypes?: string[];
  state?: string;
  labels?: string[];
  minComments?: number;
  maxIssuesPerRepo?: number;
  outputDir?: string;
}

export interface RejectedIssueRecord {
  repository: string;
  issueNumber: number;
  title: string;
  accepted: false;
  rejectionReason: string;
  category: string;
  score?: number;
}

export class GitHubIssueCollector {
  private readonly client: GitHubClient;
  private readonly classifier: GitHubIssueClassifier;
  private readonly scorer: GitHubScorer;
  private readonly extractor: GitHubConversationExtractor;

  constructor(customClient?: GitHubClient) {
    const token = process.env.GITHUB_TOKEN?.trim();
    const config: CollectorConfig = CollectorConfigSchema.parse({
      githubToken: token && token !== 'undefined' ? token : undefined,
    });
    this.client = customClient || new GitHubClient(config);
    this.classifier = new GitHubIssueClassifier();
    this.scorer = new GitHubScorer();
    this.extractor = new GitHubConversationExtractor();
  }

  /**
   * Collects, classifies, scores, and extracts SFT candidate samples from GitHub issues.
   */
  public async collect(options?: GitHubIssueCollectorOptions): Promise<SFTSample[]> {
    const repositories = options?.repositories || ['facebook/react', 'vercel/next.js', 'python/cpython'];
    const maxIssuesPerRepo = options?.maxIssuesPerRepo || 50;
    const minComments = options?.minComments ?? 1;
    const outputDir = options?.outputDir || 'output/sft/curated';
    const previewDir = path.join(path.dirname(outputDir), 'preview');

    console.log(`[GitHubCollector] Processing technical issues across ${repositories.length} repositories...`);

    const acceptedSamples: SFTSample[] = [];
    const rejectedRecords: RejectedIssueRecord[] = [];

    for (const repoStr of repositories) {
      const parts = repoStr.split('/');
      if (parts.length !== 2) continue;
      const [owner, repo] = parts;

      try {
        console.log(`[GitHubCollector] Fetching issues for "${owner}/${repo}"...`);
        const items: any[] = await this.client.getClosedIssues(owner, repo, maxIssuesPerRepo);
        const issuesOnly = items.filter((item) => !item.pull_request);

        console.log(`  [${repoStr}] Downloaded ${issuesOnly.length} closed issues.`);

        for (const issue of issuesOnly) {
          const title = issue.title || '';
          const body = issue.body || '';
          const labels = (issue.labels || []).map((l: any) => typeof l === 'string' ? l : l.name || '');
          const author = issue.user?.login || '';

          // 1. Category Classification
          const classResult = this.classifier.classify(title, body, labels, author);
          if (!classResult.isAllowed) {
            rejectedRecords.push({
              repository: `${owner}/${repo}`,
              issueNumber: issue.number,
              title,
              accepted: false,
              rejectionReason: classResult.rejectionReason || 'disallowed_category',
              category: classResult.category,
            });
            continue;
          }

          // 2. Fetch comments if >= minComments
          if ((issue.comments || 0) < minComments) {
            rejectedRecords.push({
              repository: `${owner}/${repo}`,
              issueNumber: issue.number,
              title,
              accepted: false,
              rejectionReason: 'insufficient_comments',
              category: classResult.category,
            });
            continue;
          }

          let commentsData: any[] = [];
          try {
            commentsData = await this.client.getIssueComments(owner, repo, issue.number);
          } catch {
            continue;
          }

          if (commentsData.length === 0) {
            rejectedRecords.push({
              repository: `${owner}/${repo}`,
              issueNumber: issue.number,
              title,
              accepted: false,
              rejectionReason: 'no_comments_found',
              category: classResult.category,
            });
            continue;
          }

          // 3. Conversation Extraction
          const sample = this.extractor.extractSample(issue, commentsData, `${owner}/${repo}`, [classResult.category]);
          if (!sample) {
            rejectedRecords.push({
              repository: `${owner}/${repo}`,
              issueNumber: issue.number,
              title,
              accepted: false,
              rejectionReason: 'insufficient_content',
              category: classResult.category,
            });
            continue;
          }

          // 4. Technical Usefulness Scoring
          const scoreResult = this.scorer.scoreSample(sample, classResult.category);
          if (!scoreResult.isQualified) {
            rejectedRecords.push({
              repository: `${owner}/${repo}`,
              issueNumber: issue.number,
              title,
              accepted: false,
              rejectionReason: scoreResult.rejectionReason || 'low_technical_score',
              category: classResult.category,
              score: scoreResult.score,
            });
            continue;
          }

          acceptedSamples.push(sample);
        }
      } catch (err: any) {
        console.warn(`[GitHubCollector] Warning: Could not process repository "${owner}/${repo}": ${err.message || err}`);
      }
    }

    // Save sft/curated/github.jsonl
    fs.mkdirSync(outputDir, { recursive: true });
    const curatedFile = path.join(outputDir, 'github.jsonl');
    fs.writeFileSync(curatedFile, acceptedSamples.map((s) => JSON.stringify(s)).join('\n') + '\n', 'utf-8');

    // Save preview files under output/sft/preview/
    fs.mkdirSync(previewDir, { recursive: true });

    const previewAcceptedFile = path.join(previewDir, 'github_preview.jsonl');
    const previewAcceptedSamples = acceptedSamples.slice(0, 100);
    fs.writeFileSync(previewAcceptedFile, previewAcceptedSamples.map((s) => JSON.stringify(s)).join('\n') + '\n', 'utf-8');

    // Save sft/preview/github_rejected.jsonl (representative rejected issues with reasons)
    const previewRejectedFile = path.join(previewDir, 'github_rejected.jsonl');
    fs.writeFileSync(previewRejectedFile, rejectedRecords.map((r) => JSON.stringify(r)).join('\n') + '\n', 'utf-8');

    console.log(`[GitHubCollector] Report:`);
    console.log(`  Accepted Candidates : ${acceptedSamples.length}`);
    console.log(`  Rejected Candidates : ${rejectedRecords.length}`);
    console.log(`  Preview Accepted    : ${previewAcceptedFile}`);
    console.log(`  Preview Rejected    : ${previewRejectedFile}`);
    console.log(`  Curated Output      : ${curatedFile}\n`);

    return acceptedSamples;
  }
}
