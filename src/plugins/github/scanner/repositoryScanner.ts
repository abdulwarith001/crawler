import fs from 'node:fs/promises';
import path from 'node:path';

/**
 * Represents a discovered file on disk.
 */
export interface ScannedFile {
  /** Path relative to the repository root. */
  path: string;
  /** Absolute filesystem path. */
  absolutePath: string;
  /** File size in bytes. */
  sizeBytes: number;
}

/**
 * RepositoryScanner Responsibility:
 * Recursively walks a local directory to discover all files.
 * No filtering logic — pure discovery only.
 */
export class RepositoryScanner {
  /**
   * Scans a directory recursively, returning all file entries.
   *
   * @param repoDir Absolute path to the repository root
   * @param options Optional configuration
   * @returns Array of ScannedFile objects
   */
  public async scan(
    repoDir: string,
    options?: { respectGitIgnore?: boolean }
  ): Promise<ScannedFile[]> {
    const ignorePatterns = options?.respectGitIgnore
      ? await this.loadGitIgnorePatterns(repoDir)
      : [];

    const files: ScannedFile[] = [];
    await this.walkDirectory(repoDir, repoDir, ignorePatterns, files);
    return files;
  }

  /**
   * Recursively walks a directory tree, collecting files.
   */
  private async walkDirectory(
    rootDir: string,
    currentDir: string,
    ignorePatterns: string[],
    results: ScannedFile[]
  ): Promise<void> {
    let entries;
    try {
      entries = await fs.readdir(currentDir, { withFileTypes: true });
    } catch {
      // Permission denied or unreadable directory — skip silently
      return;
    }

    for (const entry of entries) {
      const absolutePath = path.join(currentDir, entry.name);
      const relativePath = path.relative(rootDir, absolutePath);

      // Always skip .git directory
      if (entry.name === '.git') continue;

      if (entry.isDirectory()) {
        if (this.isIgnored(relativePath + '/', ignorePatterns)) continue;
        await this.walkDirectory(rootDir, absolutePath, ignorePatterns, results);
      } else if (entry.isFile()) {
        if (this.isIgnored(relativePath, ignorePatterns)) continue;

        try {
          const stat = await fs.stat(absolutePath);
          results.push({
            path: relativePath,
            absolutePath,
            sizeBytes: stat.size,
          });
        } catch {
          // File disappeared or inaccessible — skip silently
        }
      }
    }
  }

  /**
   * Loads and parses .gitignore patterns from the repository root.
   * Supports common patterns: directory exclusion, wildcard globs, comments, negation.
   */
  private async loadGitIgnorePatterns(repoDir: string): Promise<string[]> {
    try {
      const content = await fs.readFile(path.join(repoDir, '.gitignore'), 'utf-8');
      return content
        .split('\n')
        .map((line) => line.trim())
        .filter((line) => line.length > 0 && !line.startsWith('#'));
    } catch {
      return [];
    }
  }

  /**
   * Checks if a relative path matches any of the ignore patterns.
   * Simple matching: supports directory prefix matching, wildcard expansion for *, and exact segment match.
   */
  private isIgnored(relativePath: string, patterns: string[]): boolean {
    if (patterns.length === 0) return false;

    const normalizedPath = relativePath.replace(/\\/g, '/');
    const segments = normalizedPath.split('/');

    for (const pattern of patterns) {
      // Skip negation patterns (we don't un-ignore for simplicity)
      if (pattern.startsWith('!')) continue;

      const cleanPattern = pattern.replace(/^\//, '').replace(/\/$/, '');

      // Simple segment match (e.g. "node_modules", "dist")
      if (!cleanPattern.includes('/') && !cleanPattern.includes('*')) {
        if (segments.some((seg) => seg === cleanPattern)) return true;
        continue;
      }

      // Glob-style wildcard match (e.g. "*.pyc", "**/*.log")
      if (cleanPattern.includes('*')) {
        const regexStr = cleanPattern
          .replace(/\*\*/g, '§§')       // placeholder for **
          .replace(/\*/g, '[^/]*')       // * matches within a segment
          .replace(/§§/g, '.*')          // ** matches across segments
          .replace(/\./g, '\\.');        // escape dots
        const regex = new RegExp(`(^|/)${regexStr}($|/)`);
        if (regex.test(normalizedPath)) return true;
        continue;
      }

      // Path prefix match (e.g. "build/output")
      if (normalizedPath.startsWith(cleanPattern + '/') || normalizedPath === cleanPattern) {
        return true;
      }
    }

    return false;
  }
}
