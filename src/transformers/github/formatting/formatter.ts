import path from 'node:path';

/**
 * Formatter Subsystem for GitHub Transformer:
 * Formats pure source code with lightweight natural filepath comment prefixes
 * and rich metadata preserved in document metadata fields
 * adhering to modern base LLM pre-training specifications (StarCoder / DeepSeek-Coder standard).
 */
export class Formatter {
  /**
   * Cleans repository name to remove duplicate owner prefixes.
   * e.g. "abdulwarith001/abdulwarith001/always-secure" -> "abdulwarith001/always-secure"
   */
  public cleanRepoName(repo: string): string {
    if (!repo) return 'unknown/unknown';
    const parts = repo.split('/').filter(Boolean);
    if (parts.length >= 2) {
      if (parts.length > 2 && parts[0] === parts[1]) {
        return `${parts[1]}/${parts.slice(2).join('/')}`;
      }
      return `${parts[parts.length - 2]}/${parts[parts.length - 1]}`;
    }
    return repo;
  }

  /**
   * Returns lowercased file extension (e.g. .ts, .tsx, .json, .md, .dockerfile).
   */
  public getFileExtension(filePath: string): string {
    if (!filePath) return 'None';
    const base = path.basename(filePath).toLowerCase();
    if (base === 'dockerfile') return '.dockerfile';
    if (base === 'makefile') return '.makefile';
    const ext = path.extname(filePath);
    return ext ? ext.toLowerCase() : 'None';
  }

  /**
   * Generates a language-specific natural filepath comment header.
   * e.g. "// facebook/react/packages/react/src/React.js" (TypeScript/JS/Rust/Go/C++)
   * e.g. "# pallets/flask/src/flask/app.py" (Python/Ruby/Shell)
   * e.g. "-- schema/tables.sql" (SQL)
   */
  public formatFilepathComment(repo: string, filePath: string): string {
    const cleanRepo = this.cleanRepoName(repo);
    const fullPath = `${cleanRepo}/${filePath}`;
    const ext = this.getFileExtension(filePath);

    switch (ext) {
      case '.py':
      case '.sh':
      case '.bash':
      case '.zsh':
      case '.rb':
      case '.yaml':
      case '.yml':
      case '.dockerfile':
      case '.makefile':
      case '.r':
      case '.jl':
        return `# ${fullPath}`;
      case '.html':
      case '.xml':
      case '.svg':
        return `<!-- ${fullPath} -->`;
      case '.sql':
      case '.lua':
      case '.hs':
        return `-- ${fullPath}`;
      default:
        // Default C-style comments for TypeScript, JavaScript, Rust, Go, C, C++, Java, Kotlin, Swift, C#, PHP, Scala
        return `// ${fullPath}`;
    }
  }

  /**
   * Formats a GitHub file document with natural filepath prefix for repository context learning.
   */
  public formatFileDocument(
    repo: string,
    filePath: string,
    fileLanguage?: string,
    primaryLanguage?: string,
    license?: string,
    code?: string
  ): string {
    if (!code || !code.trim()) return '';
    const filepathComment = this.formatFilepathComment(repo, filePath);
    return `${filepathComment}\n${code.trim()}`;
  }

  /**
   * Formats README documentation document.
   */
  public formatReadmeDocument(
    repo: string,
    primaryLanguage?: string,
    license?: string,
    readmeContent?: string
  ): string {
    if (!readmeContent || !readmeContent.trim()) return '';
    const cleanRepo = this.cleanRepoName(repo);
    return `# ${cleanRepo}/README.md\n\n${readmeContent.trim()}`;
  }

  /**
   * Legacy formatHeader method retained for backwards compatibility.
   */
  public formatHeader(repo: string, description?: string, language?: string, license?: string): string {
    const cleanRepo = this.cleanRepoName(repo);
    const parts: string[] = [`Repository: ${cleanRepo}`];

    if (description && description.trim()) {
      parts.push(`Description: ${description.trim()}`);
    }

    parts.push(`Primary Language: ${language || 'Unknown'}`);

    if (license && license.trim()) {
      parts.push(`License: ${license.trim()}`);
    }

    return parts.join('\n');
  }

  /**
   * Formats single file block for multi-file repository document.
   */
  public formatFileBlock(filePath: string, language?: string, code?: string): string {
    if (!code || !code.trim()) return '';
    return `File: ${filePath}\n\n${code.trim()}`;
  }

  /**
   * Formats README section for multi-file repository document.
   */
  public formatReadme(readmeContent?: string): string {
    if (!readmeContent || !readmeContent.trim()) return '';
    return `README\n\n${readmeContent.trim()}`;
  }
}
