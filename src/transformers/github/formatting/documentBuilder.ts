import { FileFilter } from '../filter/fileFilter.js';
import { Formatter } from './formatter.js';
import { TransformedDocument } from '../types/index.js';

/**
 * DocumentBuilder Subsystem:
 * Assembles extracted repository datasets, filters files using FileFilter,
 * invokes Formatter for layout styling, and computes token and line metrics.
 */
export class DocumentBuilder {
  private readonly fileFilter: FileFilter;
  private readonly formatter: Formatter;

  constructor(customFilter?: FileFilter, customFormatter?: Formatter) {
    this.fileFilter = customFilter || new FileFilter();
    this.formatter = customFormatter || new Formatter();
  }

  /**
   * Assembles an extracted repository dataset into a TransformedDocument LLM training payload.
   *
   * @param rawExtracted Extracted repository JSON object
   * @param maxSizeBytes Max size threshold per file
   * @returns TransformedDocument object
   */
  public buildDocument(rawExtracted: any, maxSizeBytes = 500_000): TransformedDocument {
    const repoInfo = rawExtracted.repo || rawExtracted.repository || {};
    const rawRepo =
      typeof repoInfo === 'string'
        ? repoInfo
        : `${repoInfo.owner || rawExtracted.owner || 'unknown'}/${repoInfo.name || rawExtracted.repo || 'unknown'}`;
    const repoName = this.formatter.cleanRepoName(rawRepo);

    const description = repoInfo.description || rawExtracted.description;
    const language =
      repoInfo.primaryLanguage ||
      repoInfo.language ||
      rawExtracted.primaryLanguage ||
      rawExtracted.language ||
      'Unknown';
    const license = repoInfo.license || rawExtracted.license || 'Unknown';
    const readmeContent = rawExtracted.readme?.content || rawExtracted.readme;

    const parts: string[] = [];

    // 1. Repository Header
    parts.push(this.formatter.formatHeader(repoName, description, language, license));

    // 2. README Section
    const readmeBlock = this.formatter.formatReadme(readmeContent);
    if (readmeBlock) {
      parts.push(readmeBlock);
    }

    // 3. Source File Blocks
    const rawFiles: any[] = Array.isArray(rawExtracted.files) ? rawExtracted.files : [];
    const includedFiles: any[] = [];

    const fileBlocks: string[] = [];
    for (const file of rawFiles) {
      if (this.fileFilter.shouldIncludeFile(file, maxSizeBytes)) {
        includedFiles.push(file);
        const block = this.formatter.formatFileBlock(file.path, file.language, file.code || file.content);
        if (block) {
          fileBlocks.push(block);
        }
      }
    }

    if (fileBlocks.length > 0) {
      parts.push(`Important Source Files\n\n${fileBlocks.join('\n\n---\n\n')}`);
    }

    const fullText = parts.join('\n\n========================================\n\n');
    const totalLines = fullText.split('\n').length;
    const estimatedTokens = Math.ceil(fullText.length / 4);

    const safeSlug = repoName.replace(/[^a-zA-Z0-9_-]+/g, '-').toLowerCase();
    const id = `github-${safeSlug}`;

    return {
      id,
      source: 'github',
      title: repoName,
      repository: repoName,
      language,
      license,
      text: fullText,
      metadata: {
        transformedAt: new Date().toISOString(),
        totalFilesIncluded: includedFiles.length,
        totalLines,
        estimatedTokens,
      },
    };
  }

  /**
   * Assembles an extracted repository dataset into per-file TransformedDocument LLM training payloads.
   *
   * @param rawExtracted Extracted repository JSON object
   * @param maxSizeBytes Max size threshold per file
   * @returns Array of TransformedDocument objects
   */
  public buildDocuments(rawExtracted: any, maxSizeBytes = 500_000): TransformedDocument[] {
    const repoInfo = rawExtracted.repo || rawExtracted.repository || {};
    const rawRepo =
      typeof repoInfo === 'string'
        ? repoInfo
        : `${repoInfo.owner || rawExtracted.owner || 'unknown'}/${repoInfo.name || rawExtracted.repo || 'unknown'}`;
    const repoName = this.formatter.cleanRepoName(rawRepo);

    const description = repoInfo.description || rawExtracted.description;
    const repoLanguage =
      repoInfo.primaryLanguage ||
      repoInfo.language ||
      rawExtracted.primaryLanguage ||
      rawExtracted.language ||
      'Unknown';
    const license = repoInfo.license || rawExtracted.license || 'Unknown';
    const readmeContent = rawExtracted.readme?.content || rawExtracted.readme;

    const safeSlug = repoName.replace(/[^a-zA-Z0-9_-]+/g, '-').toLowerCase().slice(0, 64);
    const documents: TransformedDocument[] = [];

    // 1. README Document
    if (readmeContent && readmeContent.trim()) {
      const text = this.formatter.formatReadmeDocument(repoName, repoLanguage, license, readmeContent);
      documents.push({
        id: `github-${safeSlug}-readme`,
        source: 'github',
        title: `${repoName} - README.md`,
        repository: repoName,
        language: 'Markdown',
        license,
        text,
        metadata: {
          transformedAt: new Date().toISOString(),
          totalFilesIncluded: 1,
          totalLines: text.split('\n').length,
          estimatedTokens: Math.ceil(text.length / 4),
        },
      });
    }

    // 2. Per-File Documents
    const rawFiles: any[] = Array.isArray(rawExtracted.files) ? rawExtracted.files : [];
    for (const file of rawFiles) {
      if (this.fileFilter.shouldIncludeFile(file, maxSizeBytes)) {
        const filePath = file.path || file.name || 'file';
        const fileLang = file.language || repoLanguage;
        const fileCode = file.code || file.content || '';

        if (fileCode && fileCode.trim()) {
          const fullText = this.formatter.formatFileDocument(
            repoName,
            filePath,
            fileLang,
            repoLanguage,
            license,
            fileCode
          );
          const fileSlug = filePath.replace(/[^a-zA-Z0-9_-]+/g, '-').toLowerCase().slice(0, 64);

          const ext = this.formatter.getFileExtension(filePath);
          documents.push({
            id: `github-${safeSlug}-${fileSlug}`,
            source: 'github',
            title: `${repoName} - ${filePath}`,
            repository: repoName,
            language: fileLang,
            license,
            text: fullText,
            metadata: {
              repository: repoName,
              path: filePath,
              extension: ext,
              language: fileLang,
              license,
              transformedAt: new Date().toISOString(),
              totalFilesIncluded: 1,
              totalLines: fullText.split('\n').length,
              estimatedTokens: Math.ceil(fullText.length / 4),
            },
          });
        }
      }
    }

    if (documents.length === 0) {
      documents.push(this.buildDocument(rawExtracted, maxSizeBytes));
    }

    return documents;
  }
}
