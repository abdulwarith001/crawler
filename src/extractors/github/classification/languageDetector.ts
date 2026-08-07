import path from 'node:path';

/**
 * LanguageDetector Subsystem:
 * Identifies the programming language of repository files using extension and filename mappings.
 */
export class LanguageDetector {
  private readonly extensionMap: Record<string, string> = {
    // JavaScript & TypeScript
    '.ts': 'TypeScript',
    '.tsx': 'TypeScript',
    '.mts': 'TypeScript',
    '.cts': 'TypeScript',
    '.js': 'JavaScript',
    '.jsx': 'JavaScript',
    '.mjs': 'JavaScript',
    '.cjs': 'JavaScript',

    // Python
    '.py': 'Python',
    '.pyw': 'Python',
    '.ipynb': 'Jupyter Notebook',

    // Systems & Native
    '.rs': 'Rust',
    '.go': 'Go',
    '.c': 'C',
    '.h': 'C',
    '.cpp': 'C++',
    '.hpp': 'C++',
    '.cc': 'C++',
    '.cxx': 'C++',
    '.java': 'Java',
    '.kt': 'Kotlin',
    '.kts': 'Kotlin',
    '.swift': 'Swift',
    '.cs': 'C#',
    '.rb': 'Ruby',
    '.php': 'PHP',

    // Shell & Scripts
    '.sh': 'Shell',
    '.bash': 'Shell',
    '.zsh': 'Shell',
    '.ps1': 'PowerShell',

    // Data & Config
    '.json': 'JSON',
    '.json5': 'JSON',
    '.jsonc': 'JSON',
    '.yaml': 'YAML',
    '.yml': 'YAML',
    '.toml': 'TOML',
    '.xml': 'XML',
    '.sql': 'SQL',
    '.graphql': 'GraphQL',
    '.gql': 'GraphQL',

    // Web & Markup
    '.html': 'HTML',
    '.htm': 'HTML',
    '.css': 'CSS',
    '.scss': 'SCSS',
    '.sass': 'Sass',
    '.less': 'Less',
    '.vue': 'Vue',
    '.svelte': 'Svelte',
    '.md': 'Markdown',
    '.markdown': 'Markdown',
    '.mdx': 'MDX',
  };

  private readonly filenameMap: Record<string, string> = {
    dockerfile: 'Dockerfile',
    makefile: 'Makefile',
    cmakelists: 'CMake',
    jenkinsfile: 'Groovy',
    vagrantfile: 'Ruby',
    gemfile: 'Ruby',
    procfile: 'Procfile',
  };

  /**
   * Detects programming language based on file path extension or special filename.
   *
   * @param filePath Relative or absolute file path
   * @returns Programming language string (or 'Unknown')
   */
  public detectLanguage(filePath: string): string {
    const filename = path.basename(filePath).toLowerCase();

    // Check special filename map (e.g. Dockerfile, Makefile)
    if (Object.prototype.hasOwnProperty.call(this.filenameMap, filename)) {
      return this.filenameMap[filename];
    }
    const cleanFilename = filename.split('.')[0];
    if (Object.prototype.hasOwnProperty.call(this.filenameMap, cleanFilename)) {
      return this.filenameMap[cleanFilename];
    }

    // Check extension map
    const ext = path.extname(filePath).toLowerCase();
    if (ext && Object.prototype.hasOwnProperty.call(this.extensionMap, ext)) {
      return this.extensionMap[ext];
    }

    return 'Unknown';
  }
}
