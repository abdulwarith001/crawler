import path from 'node:path';

/**
 * Formatter Subsystem for GitHub Transformer:
 * Formats repository headers and source file blocks with single-line Key: Value metadata headers
 * and clean code blocks matching the unified LLM training document specification layout.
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
   * Formats a GitHub file document with metadata header matching the exact LLM specification:
   *
   * Repository: <repo>
   * Path: <path>
   * Extension: <ext>
   * Language: <fileLang>
   * Primary Language: <primaryLang>
   * License: <license>
   *
   * Code:
   * <code>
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

    const cleanRepo = this.cleanRepoName(repo);
    const ext = this.getFileExtension(filePath);
    const fileLang = fileLanguage || primaryLanguage || 'Text';
    const primLang = primaryLanguage || 'Unknown';
    const lic = license && license.trim() ? license.trim() : 'Unknown';

    const header = [
      `Repository: ${cleanRepo}`,
      `Path: ${filePath}`,
      `Extension: ${ext}`,
      `Language: ${fileLang}`,
      `Primary Language: ${primLang}`,
      `License: ${lic}`,
    ].join('\n');

    return `${header}\n\nCode:\n${code}`;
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
    const primLang = primaryLanguage || 'Unknown';
    const lic = license && license.trim() ? license.trim() : 'Unknown';

    const header = [
      `Repository: ${cleanRepo}`,
      `Path: README.md`,
      `Extension: .md`,
      `Language: Markdown`,
      `Primary Language: ${primLang}`,
      `License: ${lic}`,
    ].join('\n');

    return `${header}\n\nREADME:\n${readmeContent.trim()}`;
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

  public formatReadme(readmeContent?: string): string {
    if (!readmeContent || !readmeContent.trim()) return '';
    return `README:\n${readmeContent.trim()}`;
  }

  public formatFileBlock(filePath: string, language?: string, code?: string): string {
    if (!code || !code.trim()) return '';
    const ext = this.getFileExtension(filePath);
    return `Path: ${filePath}\nExtension: ${ext}\nLanguage: ${language || 'Text'}\n\nCode:\n${code}`;
  }
}
