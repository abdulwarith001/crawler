import crypto from 'node:crypto';
import { ExtractedDevDocsDataset, ExtractedDevDocsArticle } from '../../../extractors/devdocs/types/index.js';
import { TransformedDevDocsDocument } from '../types/index.js';

export class DevDocsDocumentBuilder {
  /**
   * Builds an array of TransformedDevDocsDocument objects from an extracted dataset.
   *
   * @param dataset ExtractedDevDocsDataset object
   * @param minChars Minimum content characters required to keep article
   * @returns Array of TransformedDevDocsDocument
   */
  public buildDocuments(
    dataset: ExtractedDevDocsDataset,
    minChars = 20
  ): TransformedDevDocsDocument[] {
    const documents: TransformedDevDocsDocument[] = [];

    for (const article of dataset.articles) {
      if (!article.markdown || article.markdown.length < minChars) {
        continue;
      }

      const doc = this.buildSingleDocument(dataset, article);
      documents.push(doc);
    }

    return documents;
  }

  /**
   * Builds a single TransformedDevDocsDocument from an article.
   */
  public buildSingleDocument(
    dataset: ExtractedDevDocsDataset,
    article: ExtractedDevDocsArticle
  ): TransformedDevDocsDocument {
    const cleanSlug = dataset.slug.replace(/[^a-zA-Z0-9._-]/g, '-').toLowerCase();
    const cleanPath = article.path.replace(/[^a-zA-Z0-9._-]/g, '-').toLowerCase();
    const id = `devdocs-${cleanSlug}-${cleanPath}`;

    // Line 1 language-aware comment header
    const virtualPath = `devdocs/${dataset.slug}/${article.path}.md`;
    const header = this.formatFilepathHeader(virtualPath, dataset.slug);
    const bodyText = `${header}\n${article.markdown.trim()}`;

    const totalLines = bodyText.split('\n').length;
    const estimatedTokens = Math.ceil(bodyText.length / 4);

    return {
      id,
      source: 'devdocs',
      title: article.title || article.path,
      technology: dataset.name || dataset.slug,
      version: dataset.version || dataset.release || undefined,
      text: bodyText,
      metadata: {
        slug: dataset.slug,
        path: article.path,
        name: dataset.name,
        type: article.type || dataset.type,
        version: dataset.version,
        release: dataset.release,
        attribution: dataset.attribution,
        homeUrl: dataset.homeUrl,
        sourceCodeUrl: dataset.sourceCodeUrl,
        totalLines,
        estimatedTokens,
        crawledAt: new Date().toISOString(),
      },
    };
  }

  private formatFilepathHeader(filePath: string, slug: string): string {
    const baseSlug = slug.split('~')[0].toLowerCase();
    if (['python', 'bash', 'linux', 'yaml', 'docker'].includes(baseSlug)) {
      return `# ${filePath}`;
    }
    if (['html', 'xml'].includes(baseSlug)) {
      return `<!-- ${filePath} -->`;
    }
    if (['sql', 'postgresql', 'sqlite'].includes(baseSlug)) {
      return `-- ${filePath}`;
    }
    // Default JS/TS/Rust/Go/C/C++/Java/C#/general comment style
    return `// ${filePath}`;
  }
}
