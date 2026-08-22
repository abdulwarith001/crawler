/**
 * GroupExtractor: Canonical entity group key extraction across all 9 corpus sources.
 * 
 * Guarantees that all documents belonging to the same entity (repository, book work,
 * thread, article, doc family, or URL entity) share the exact same Group Key.
 */

import { CorpusDocument } from '../../corpus/types/index.js';
import { extractCommonCrawlGroupKey } from './commonCrawlClassifier.js';

export interface GroupExtractionResult {
  groupKey: string;
  entityType: string;
  source: string;
}

export class GroupExtractor {
  /**
   * Resolves the canonical entity group key for any CorpusDocument.
   */
  public static extractGroup(doc: CorpusDocument, sourceName?: string): GroupExtractionResult {
    const src = (doc.source || sourceName || 'unknown').toLowerCase();
    const meta = (doc.metadata || {}) as Record<string, any>;
    const docId = doc.id || 'orphan_doc';

    switch (src) {
      case 'github': {
        // GitHub: Group strictly by repository (owner/repo)
        const rawRepo =
          meta.repository ||
          (doc as any).repository ||
          (doc.title && doc.title.includes('/') ? doc.title : null) ||
          (docId.includes(':') ? docId.split(':')[0] : null);

        const groupKey = rawRepo ? `github:repo:${rawRepo.trim().toLowerCase()}` : `github:doc:${docId}`;
        return { groupKey, entityType: 'repository', source: src };
      }

      case 'books': {
        // Books: Group by bundleId, masterTitle, or title
        const bundleId = meta.bundleInfo?.bundleId;
        const masterTitle = meta.bundleInfo?.masterTitle || meta.masterTitle;
        const bookTitle = doc.title || (doc as any).title;

        const workKey = bundleId || masterTitle || bookTitle;
        const groupKey = workKey ? `books:work:${workKey.trim().toLowerCase()}` : `books:doc:${docId}`;
        return { groupKey, entityType: 'book_work', source: src };
      }

      case 'stackoverflow': {
        // Stack Overflow: Group by questionId (question + all answers stay together)
        const qId = meta.questionId ?? (doc as any).questionId;
        const groupKey = qId !== undefined && qId !== null ? `so:question:${qId}` : `so:doc:${docId}`;
        return { groupKey, entityType: 'qa_thread', source: src };
      }

      case 'wikipedia': {
        // Wikipedia: Group by canonical article title or URL
        const title = doc.title || (doc as any).title;
        const url = meta.url || (doc as any).url;
        const articleKey = title || url;
        const groupKey = articleKey ? `wiki:article:${articleKey.trim().toLowerCase()}` : `wiki:doc:${docId}`;
        return { groupKey, entityType: 'article', source: src };
      }

      case 'devdocs': {
        // DevDocs: Group by technology and top-level subpath family (e.g. rust/std, react/hooks)
        const tech = (doc as any).technology || meta.technology || 'unknown';
        const docPath = meta.path ? String(meta.path).replace(/^\/+/, '').split('/')[0] : '';
        const family = docPath ? `${tech}/${docPath}` : tech;
        const groupKey = `devdocs:family:${family.toLowerCase()}`;
        return { groupKey, entityType: 'doc_family', source: src };
      }

      case 'documentation': {
        // Documentation: Group by canonical hostname + root section
        const rawUrl = meta.url || (doc as any).url;
        if (rawUrl && typeof rawUrl === 'string') {
          try {
            const parsed = new URL(rawUrl);
            const host = parsed.hostname.toLowerCase().replace(/^www\./, '');
            const rootPath = parsed.pathname.replace(/^\/+/, '').split('/')[0] || '';
            const docKey = rootPath ? `${host}/${rootPath}` : host;
            return { groupKey: `doc:site:${docKey}`, entityType: 'doc_site', source: src };
          } catch {
            // fallback below
          }
        }
        return { groupKey: `doc:entry:${docId}`, entityType: 'doc_entry', source: src };
      }

      case 'reddit': {
        // Reddit: Group by submissionId / post thread
        const subId = meta.submissionId || meta.threadId;
        let cleanId = subId;
        if (!cleanId && docId.startsWith('reddit-')) {
          const parts = docId.split('-');
          cleanId = parts.slice(2).join('-');
        }
        const groupKey = cleanId ? `reddit:thread:${cleanId.toLowerCase()}` : `reddit:doc:${docId}`;
        return { groupKey, entityType: 'discussion_thread', source: src };
      }

      case 'cp':
      case 'competitive_programming': {
        // Competitive Programming: Group by problem identifier
        const probId = meta.problemId || meta.id || docId;
        const groupKey = probId ? `cp:problem:${String(probId).trim().toLowerCase()}` : `cp:doc:${docId}`;
        return { groupKey, entityType: 'problem', source: src };
      }

      case 'commoncrawl': {
        // Common Crawl: Two-tier URL entity resolution
        const rawUrl = meta.url || (doc as any).url || '';
        const groupKey = extractCommonCrawlGroupKey(rawUrl, `cc:doc:${docId}`);
        return { groupKey, entityType: 'url_entity', source: src };
      }

      default: {
        // Generic fallback: preserve any explicit groupId or fallback to doc ID
        const genericGroup = meta.groupId || meta.repository || meta.url || docId;
        return { groupKey: `generic:${src}:${genericGroup}`, entityType: 'generic_group', source: src };
      }
    }
  }
}
