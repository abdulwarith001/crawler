import { SFTMessage, SFTSample } from '../../../sft/types.js';

export interface GitHubIssuePayload {
  id: number;
  number: number;
  title: string;
  body: string;
  html_url: string;
  created_at: string;
  updated_at?: string;
  closed_at?: string;
  labels?: Array<{ name: string }>;
  user?: { login: string };
  comments?: number;
}

export interface GitHubCommentPayload {
  id: number;
  body: string;
  created_at: string;
  user?: { login: string };
  reactions?: Record<string, number>;
}

export class GitHubConversationExtractor {
  /**
   * Extracts a structured SFTSample from a GitHub Issue and its comment thread.
   * Preserves genuine multi-turn user/maintainer exchanges or falls back cleanly
   * to (Issue Title + Body) -> (Top Technical Resolution Comment).
   */
  public extractSample(
    issue: GitHubIssuePayload,
    comments: GitHubCommentPayload[],
    repository: string,
    taskType: string[]
  ): SFTSample | null {
    const issueAuthor = issue.user?.login || 'issue_author';
    const cleanTitle = issue.title.trim();
    const cleanBody = issue.body.trim();

    if (!cleanTitle || !cleanBody || cleanBody.length < 20) {
      return null;
    }

    const issueText = `${cleanTitle}\n\n${cleanBody}`;

    // Filter valid comments (non-empty, >= 20 chars)
    const validComments = comments.filter((c) => c.body && c.body.trim().length >= 20);
    if (validComments.length === 0) return null;

    // Check if thread contains genuine multi-turn interaction (e.g. Issue Author <-> Maintainer/Responder)
    const multiTurnMessages: SFTMessage[] = [];

    // Turn 1: Original User Issue
    multiTurnMessages.push({ role: 'user', content: issueText });

    let currentRole: 'user' | 'assistant' = 'user';

    for (const comment of validComments) {
      const commentAuthor = comment.user?.login || 'commenter';
      const isIssueAuthor = commentAuthor === issueAuthor;
      const targetRole: 'user' | 'assistant' = isIssueAuthor ? 'user' : 'assistant';

      // Only append when role alternates to maintain clean conversation turns
      if (targetRole !== currentRole) {
        multiTurnMessages.push({ role: targetRole, content: comment.body.trim() });
        currentRole = targetRole;
      }
    }

    // Must end with assistant turn and contain at least 2 messages
    if (multiTurnMessages.length >= 2 && multiTurnMessages[multiTurnMessages.length - 1].role === 'assistant') {
      const topComment = validComments[0];
      return {
        id: `sft_gh_${issue.id}_${topComment.id}`,
        source: 'github',
        messages: multiTurnMessages,
        metadata: {
          sourceType: 'issue',
          repository,
          issueNumber: issue.number,
          createdAt: issue.created_at,
          updatedAt: issue.updated_at || issue.created_at,
          closedAt: issue.closed_at || null,
          labels: (issue.labels || []).map((l) => l.name),
          commentCount: issue.comments || comments.length,
          taskType,
          isAccepted: true,
          score: (topComment.reactions?.['+1'] || 0) + 5,
        },
      };
    }

    // Fallback: Pick top technical resolution comment (sorted by upvotes/reactions)
    const sortedComments = [...validComments].sort((a, b) => {
      const aScore = (a.reactions?.['+1'] || 0) + (a.body.includes('```') ? 3 : 0);
      const bScore = (b.reactions?.['+1'] || 0) + (b.body.includes('```') ? 3 : 0);
      return bScore - aScore;
    });

    const bestComment = sortedComments[0];
    if (!bestComment) return null;

    return {
      id: `sft_gh_${issue.id}_${bestComment.id}`,
      source: 'github',
      messages: [
        { role: 'user', content: issueText },
        { role: 'assistant', content: bestComment.body.trim() },
      ],
      metadata: {
        sourceType: 'issue',
        repository,
        issueNumber: issue.number,
        createdAt: issue.created_at,
        updatedAt: issue.updated_at || issue.created_at,
        closedAt: issue.closed_at || null,
        labels: (issue.labels || []).map((l) => l.name),
        commentCount: issue.comments || comments.length,
        taskType,
        isAccepted: true,
        score: (bestComment.reactions?.['+1'] || 0) + 5,
      },
    };
  }
}
