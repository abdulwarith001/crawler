/**
 * LanguageDetector Responsibility:
 * Modular, extensible mapping of file paths and extensions to programming languages.
 */
export class LanguageDetector {
  private readonly extensionMap: Map<string, string>;

  constructor() {
    this.extensionMap = new Map<string, string>([
      ['js', 'JavaScript'],
      ['jsx', 'JavaScript'],
      ['mjs', 'JavaScript'],
      ['cjs', 'JavaScript'],
      ['ts', 'TypeScript'],
      ['tsx', 'TypeScript'],
      ['py', 'Python'],
      ['pyw', 'Python'],
      ['go', 'Go'],
      ['rs', 'Rust'],
      ['java', 'Java'],
      ['kt', 'Kotlin'],
      ['kts', 'Kotlin'],
      ['swift', 'Swift'],
      ['c', 'C'],
      ['h', 'C'],
      ['cpp', 'C++'],
      ['hpp', 'C++'],
      ['cc', 'C++'],
      ['cxx', 'C++'],
      ['cs', 'C#'],
      ['php', 'PHP'],
      ['rb', 'Ruby'],
      ['scala', 'Scala'],
      ['sh', 'Shell'],
      ['bash', 'Shell'],
      ['zsh', 'Shell'],
      ['html', 'HTML'],
      ['htm', 'HTML'],
      ['css', 'CSS'],
      ['scss', 'CSS'],
      ['less', 'CSS'],
      ['md', 'Markdown'],
      ['markdown', 'Markdown'],
      ['json', 'JSON'],
      ['yaml', 'YAML'],
      ['yml', 'YAML'],
      ['xml', 'XML'],
      ['sql', 'SQL'],
    ]);
  }

  /**
   * Detects the programming language for a given file path.
   * @param path Relative file path string
   * @returns Detected language string or "Unknown"
   */
  public detectLanguage(path: string): string {
    const lowerPath = path.toLowerCase();

    // Check special filenames
    const filename = lowerPath.split('/').pop() || lowerPath;
    if (filename === 'dockerfile') return 'Docker';
    if (filename === 'makefile') return 'Make';

    const lastDotIndex = filename.lastIndexOf('.');
    if (lastDotIndex === -1 || lastDotIndex === filename.length - 1) {
      return 'Unknown';
    }

    const ext = filename.slice(lastDotIndex + 1);
    return this.extensionMap.get(ext) || 'Unknown';
  }
}
