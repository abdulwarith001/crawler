export type GitHubIssueCategory =
  | 'technical_question'
  | 'bug_report'
  | 'debugging'
  | 'troubleshooting'
  | 'configuration'
  | 'deployment'
  | 'dependency'
  | 'api_usage'
  | 'performance'
  | 'architecture'
  | 'design'
  | 'compatibility'
  | 'documentation_problem'
  | 'announcement'
  | 'release'
  | 'community'
  | 'social'
  | 'bot'
  | 'other';

export interface ClassificationResult {
  category: GitHubIssueCategory;
  isAllowed: boolean;
  rejectionReason?: string;
}

const ALLOWED_CATEGORIES: Set<GitHubIssueCategory> = new Set([
  'technical_question',
  'bug_report',
  'debugging',
  'troubleshooting',
  'configuration',
  'deployment',
  'dependency',
  'api_usage',
  'performance',
  'architecture',
  'design',
  'compatibility',
  'documentation_problem',
]);

/**
 * Deterministic GitHub Issue Classifier.
 * Inspects issue title, body, labels, and author patterns to assign a category
 * and determine if it represents a valid technical Q&A interaction.
 */
export class GitHubIssueClassifier {
  public classify(title: string, body: string, labels: string[] = [], author: string = ''): ClassificationResult {
    const cleanTitle = title.trim();
    const cleanBody = body.trim();
    const lowerTitle = cleanTitle.toLowerCase();
    const lowerBody = cleanBody.toLowerCase();
    const lowerLabels = labels.map((l) => l.toLowerCase());
    const lowerAuthor = author.toLowerCase();

    // 1. Bot check
    if (
      lowerAuthor.includes('bot') ||
      lowerAuthor.includes('dependabot') ||
      lowerAuthor.includes('renovate') ||
      lowerAuthor.includes('stale') ||
      lowerTitle.startsWith('bump ') ||
      lowerTitle.startsWith('chore(deps)')
    ) {
      return { category: 'bot', isAllowed: false, rejectionReason: 'bot' };
    }

    // 2. Thank-you / Community / Social check
    if (
      lowerTitle.includes('thank you') ||
      lowerTitle.includes('thanks for') ||
      lowerTitle.includes('appreciation') ||
      lowerTitle.includes('happy new year') ||
      lowerTitle.includes('congratulations') ||
      (lowerTitle.includes('facebook engineers') && lowerTitle.includes('thank you')) ||
      (lowerBody.includes('thank you for all your hard work') && lowerBody.includes('reactiflux'))
    ) {
      return { category: 'social', isAllowed: false, rejectionReason: 'community_announcement' };
    }

    // 3. Release & Roadmap Announcement check
    if (
      /\bv?\d+\.\d+(\.\d+)?\s*(rc|beta|alpha|release|changelog)\b/i.test(cleanTitle) ||
      lowerTitle.endsWith(' rc') ||
      lowerTitle.includes(' release candidate') ||
      lowerTitle.includes('changelog') ||
      lowerTitle.includes('roadmap') ||
      lowerTitle.includes('newsletter')
    ) {
      return { category: 'release', isAllowed: false, rejectionReason: 'release_post' };
    }

    // 4. Feature Announcement with no technical discussion check
    if (
      (lowerTitle.startsWith('announcement:') || lowerTitle.startsWith('notice:')) &&
      !lowerBody.includes('error') &&
      !lowerBody.includes('how to')
    ) {
      return { category: 'announcement', isAllowed: false, rejectionReason: 'announcement' };
    }

    // 5. Technical Category Classification via signals & labels

    // Category: Bug Report / Debugging
    if (
      lowerLabels.some((l) => l.includes('bug') || l.includes('issue') || l.includes('defect') || l.includes('error')) ||
      lowerTitle.includes('bug') ||
      lowerTitle.includes('error') ||
      lowerTitle.includes('exception') ||
      lowerTitle.includes('crash') ||
      lowerTitle.includes('failed') ||
      lowerTitle.includes('fails') ||
      lowerTitle.includes('broken') ||
      lowerTitle.includes('cannot') ||
      lowerTitle.includes("can't") ||
      lowerTitle.includes('unexpected')
    ) {
      return { category: 'bug_report', isAllowed: true };
    }

    // Category: Configuration / Environment
    if (
      lowerLabels.some((l) => l.includes('config') || l.includes('env') || l.includes('setup')) ||
      lowerTitle.includes('config') ||
      lowerTitle.includes('setting') ||
      lowerTitle.includes('setup') ||
      lowerTitle.includes('install')
    ) {
      return { category: 'configuration', isAllowed: true };
    }

    // Category: Deployment / CI
    if (
      lowerLabels.some((l) => l.includes('deploy') || l.includes('build') || l.includes('ci')) ||
      lowerTitle.includes('deploy') ||
      lowerTitle.includes('docker') ||
      lowerTitle.includes('build failure')
    ) {
      return { category: 'deployment', isAllowed: true };
    }

    // Category: Dependency / Compatibility
    if (
      lowerLabels.some((l) => l.includes('dependency') || l.includes('compatibility')) ||
      lowerTitle.includes('compatibility') ||
      lowerTitle.includes('conflict') ||
      lowerTitle.includes('peer dependency')
    ) {
      return { category: 'dependency', isAllowed: true };
    }

    // Category: Performance / Memory
    if (
      lowerLabels.some((l) => l.includes('performance') || l.includes('memory') || l.includes('leak')) ||
      lowerTitle.includes('performance') ||
      lowerTitle.includes('memory leak') ||
      lowerTitle.includes('slow') ||
      lowerTitle.includes('timeout')
    ) {
      return { category: 'performance', isAllowed: true };
    }

    // Category: API Usage / Technical Question
    if (
      lowerTitle.startsWith('how to') ||
      lowerTitle.startsWith('how do i') ||
      lowerTitle.startsWith('why does') ||
      lowerTitle.startsWith('why is') ||
      lowerTitle.includes('usage') ||
      lowerTitle.includes('how can')
    ) {
      return { category: 'api_usage', isAllowed: true };
    }

    // Fallback Check for Technical Body Signals
    const technicalKeywords = [
      'error',
      'exception',
      'stack trace',
      'traceback',
      'crash',
      'failed',
      'failure',
      'does not work',
      "isn't working",
      'not working',
      'broken',
      'unexpected',
      'bug',
      'regression',
      'warning',
      'timeout',
      'cannot',
      "can't",
      'unable',
      'how do i',
      'why does',
      'what causes',
      'how can i',
    ];

    const containsTechnicalSignal = technicalKeywords.some((kw) => lowerBody.includes(kw) || lowerTitle.includes(kw));

    if (containsTechnicalSignal) {
      return { category: 'technical_question', isAllowed: true };
    }

    return { category: 'other', isAllowed: false, rejectionReason: 'no_technical_problem' };
  }
}
