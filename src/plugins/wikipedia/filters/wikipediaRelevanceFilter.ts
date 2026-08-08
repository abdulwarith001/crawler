import { NamespaceFilter } from './namespaceFilter.js';
import { WikiUrlNormalizer } from './wikiUrlNormalizer.js';
import {
  TECHNICAL_EXACT_ALIASES,
  SEED_TOPIC_PROFILES,
  POSITIVE_TECHNICAL_KEYWORDS,
  ALLOWED_TECHNICAL_HISTORY_PATTERNS,
  REGIONAL_HISTORY_PENALTY_PATTERNS,
  LIST_OR_TIMELINE_PATTERNS,
  NON_TECHNICAL_ENTITY_PATTERNS,
  NON_TECHNICAL_KEYWORDS,
  RelevanceThresholds,
  DEFAULT_RELEVANCE_THRESHOLDS,
} from '../config/wikiTopicProfiles.js';

export interface RelevanceEvaluationContext {
  candidateUrl: string;
  depth: number;
  seedTopic: string;
  parentUrl?: string | null;
  parentTitle?: string | null;
  parentScore?: number;
}

export interface RelevanceSignalBreakdown {
  technicalExactAlias: number;
  seedKeyword: number;
  technicalKeyword: number;
  allowedHistoryBonus: number;
  parentBonus: number;
  historyPenalty: number;
  geographicPenalty: number;
  listPenalty: number;
  nonTechnicalPenalty: number;
}

export interface RelevanceEvaluationResult {
  allowed: boolean;
  score: number;
  reason: string;
  title: string;
  candidateUrl: string;
  depth: number;
  seedTopic: string;
  parentUrl: string | null;
  signals: RelevanceSignalBreakdown;
}

/**
 * WikipediaRelevanceFilter Subsystem:
 * Evaluates candidate Wikipedia URLs BEFORE they enter the BFS crawl queue.
 * Computes title-first relevance scores considering title, seed profile, acronym aliases,
 * positive technical signals, parent context, and negative drift penalties, enforcing depth-aware thresholds.
 */
export class WikipediaRelevanceFilter {
  private readonly namespaceFilter: NamespaceFilter;
  private readonly urlNormalizer: WikiUrlNormalizer;
  private readonly thresholds: RelevanceThresholds;
  private readonly nonTechnicalRegexes: RegExp[];

  constructor(customThresholds?: Partial<RelevanceThresholds>) {
    this.namespaceFilter = new NamespaceFilter();
    this.urlNormalizer = new WikiUrlNormalizer();
    this.thresholds = {
      ...DEFAULT_RELEVANCE_THRESHOLDS,
      ...customThresholds,
    };
    this.nonTechnicalRegexes = NON_TECHNICAL_KEYWORDS.map(
      (kw) => new RegExp(`\\b${kw}\\b`, 'i')
    );
  }

  /**
   * Evaluates whether a candidate Wikipedia URL is sufficiently relevant to be queued for crawling.
   *
   * @param context Context containing candidate URL, depth, seed topic, parent info, and parent score
   * @returns RelevanceEvaluationResult object containing decision, score, and signals breakdown
   */
  public evaluate(context: RelevanceEvaluationContext): RelevanceEvaluationResult {
    const { candidateUrl, depth, seedTopic, parentUrl = null, parentScore = 0 } = context;

    const normalizedUrl = this.urlNormalizer.normalize(candidateUrl) || candidateUrl;
    const title = this.urlNormalizer.extractTitle(normalizedUrl) || candidateUrl;
    const slug = title.toLowerCase().replace(/[\s\-\_]+/g, '_');
    const titleText = title.replace(/_/g, ' ').toLowerCase().trim();

    // Strip parenthetical disambiguation for alias matching (e.g. "RSA_(cryptosystem)" -> "rsa")
    const titleBase = titleText.replace(/\s*\(.*?\)\s*/g, '').trim();
    const slugBase = slug.replace(/_?\([^\)]*\)_?/g, '').trim();

    // 1. Namespace Check
    const nsCheck = this.namespaceFilter.isAllowed(normalizedUrl);
    if (!nsCheck.allowed) {
      return {
        allowed: false,
        score: -100,
        reason: nsCheck.reason || 'forbidden_namespace',
        title,
        candidateUrl: normalizedUrl,
        depth,
        seedTopic,
        parentUrl: parentUrl || null,
        signals: {
          technicalExactAlias: 0,
          seedKeyword: 0,
          technicalKeyword: 0,
          allowedHistoryBonus: 0,
          parentBonus: 0,
          historyPenalty: 0,
          geographicPenalty: 0,
          listPenalty: 0,
          nonTechnicalPenalty: -100,
        },
      };
    }

    // 2. Depth 0 (Seed topic): Always accept
    if (depth === 0) {
      return {
        allowed: true,
        score: 100.0,
        reason: 'seed_topic',
        title,
        candidateUrl: normalizedUrl,
        depth,
        seedTopic,
        parentUrl: null,
        signals: {
          technicalExactAlias: 100,
          seedKeyword: 0,
          technicalKeyword: 0,
          allowedHistoryBonus: 0,
          parentBonus: 0,
          historyPenalty: 0,
          geographicPenalty: 0,
          listPenalty: 0,
          nonTechnicalPenalty: 0,
        },
      };
    }

    const signals: RelevanceSignalBreakdown = {
      technicalExactAlias: 0,
      seedKeyword: 0,
      technicalKeyword: 0,
      allowedHistoryBonus: 0,
      parentBonus: 0,
      historyPenalty: 0,
      geographicPenalty: 0,
      listPenalty: 0,
      nonTechnicalPenalty: 0,
    };

    // 3. Exact Technical Alias / Acronym Check
    if (
      TECHNICAL_EXACT_ALIASES.has(titleText) ||
      TECHNICAL_EXACT_ALIASES.has(slug) ||
      TECHNICAL_EXACT_ALIASES.has(titleBase) ||
      TECHNICAL_EXACT_ALIASES.has(slugBase) ||
      titleText === seedTopic.toLowerCase() ||
      titleBase === seedTopic.toLowerCase()
    ) {
      signals.technicalExactAlias = 6.0;
    }

    // 4. Allowed Technical History Pattern Check
    for (const pattern of ALLOWED_TECHNICAL_HISTORY_PATTERNS) {
      if (pattern.test(slug)) {
        signals.allowedHistoryBonus = 5.5;
        break;
      }
    }

    // 5. Seed Profile & Seed Topic Keyword Matching
    const seedProfile = SEED_TOPIC_PROFILES[seedTopic.toLowerCase()] || [];
    let seedMatches = 0;

    for (const kw of seedProfile) {
      const normKw = kw.toLowerCase();
      if (titleText.includes(normKw) || slug.includes(normKw.replace(/ /g, '_'))) {
        seedMatches += 1;
      }
    }

    if (seedTopic.toLowerCase() !== 'computer science' && titleText.includes(seedTopic.toLowerCase())) {
      seedMatches += 1;
    }

    signals.seedKeyword = Math.min(seedMatches * 3.0, 6.0);

    // 6. Positive Technical Title Signals
    let techMatches = 0;
    for (const genKw of POSITIVE_TECHNICAL_KEYWORDS) {
      const normGenKw = genKw.toLowerCase();
      if (titleText.includes(normGenKw) || slug.includes(normGenKw.replace(/ /g, '_'))) {
        techMatches += 1;
      }
    }

    signals.technicalKeyword = Math.min(techMatches * 2.0, 4.0);

    // 7. Parent Article Context Contribution (Fractional, capped)
    if (parentScore > 0 && parentScore < 100) {
      signals.parentBonus = Number(Math.min(parentScore * 0.15, 1.5).toFixed(2));
    }

    // 8. Regional/Geographic History Penalties
    for (const pattern of REGIONAL_HISTORY_PENALTY_PATTERNS) {
      if (pattern.test(slug)) {
        signals.historyPenalty = -6.0;
        break;
      }
    }

    // 9. Generic List / Timeline / Outline Penalties
    for (const pattern of LIST_OR_TIMELINE_PATTERNS) {
      if (pattern.test(slug)) {
        if (signals.technicalExactAlias === 0 && signals.seedKeyword === 0) {
          signals.listPenalty = -3.0;
        }
        break;
      }
    }

    // 10. Non-Technical Entity & Keyword Penalties
    for (const pattern of NON_TECHNICAL_ENTITY_PATTERNS) {
      if (pattern.test(slug)) {
        signals.nonTechnicalPenalty = -5.0;
        break;
      }
    }

    if (signals.nonTechnicalPenalty === 0) {
      for (const regex of this.nonTechnicalRegexes) {
        if (regex.test(titleText)) {
          signals.nonTechnicalPenalty = -5.0;
          break;
        }
      }
    }

    const totalScore =
      signals.technicalExactAlias +
      signals.allowedHistoryBonus +
      signals.seedKeyword +
      signals.technicalKeyword +
      signals.parentBonus +
      signals.historyPenalty +
      signals.geographicPenalty +
      signals.listPenalty +
      signals.nonTechnicalPenalty;

    const threshold = depth === 1 ? this.thresholds.depth1 : this.thresholds.depth2;
    const allowed = totalScore >= threshold;
    const reason = allowed ? 'passed_relevance_threshold' : 'below_relevance_threshold';

    return {
      allowed,
      score: Number(totalScore.toFixed(2)),
      reason,
      title,
      candidateUrl: normalizedUrl,
      depth,
      seedTopic,
      parentUrl: parentUrl || null,
      signals,
    };
  }
}
