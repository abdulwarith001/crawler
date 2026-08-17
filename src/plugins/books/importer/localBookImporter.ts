import * as crypto from 'node:crypto';
import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import type { BookFormat, BookSourceMetadata, BooksConfig } from '../types/index.js';

export interface LocalImportResult {
  sourcePath: string;
  success: boolean;
  rawPath?: string;
  metaPath?: string;
  metadata?: BookSourceMetadata;
  error?: string;
}

const SUPPORTED_EXTENSIONS: Record<string, BookFormat> = {
  '.txt': 'txt',
  '.epub': 'epub',
  '.html': 'html',
  '.htm': 'html',
  '.md': 'md',
  '.markdown': 'md',
  '.pdf': 'pdf',
};

export class LocalBookImporter {
  private config: BooksConfig;

  constructor(config: BooksConfig) {
    this.config = config;
  }

  async importAll(log: (msg: string) => void = console.log): Promise<LocalImportResult[]> {
    if (!this.config.localSources || this.config.localSources.length === 0) {
      return [];
    }

    const outputDir = path.join(this.config.outputDir, 'local');
    await fs.mkdir(outputDir, { recursive: true });

    const discoveredFiles = new Set<string>();

    for (const pattern of this.config.localSources) {
      await this.scanPathOrPattern(pattern, discoveredFiles);
    }

    log(`[LocalBookImporter] Found ${discoveredFiles.size} candidate local book file(s).`);

    const results: LocalImportResult[] = [];

    for (const filePath of discoveredFiles) {
      try {
        const result = await this.importFile(filePath, outputDir);
        if (result.success) {
          log(`[LocalBookImporter] ✅ Ingested "${result.metadata?.originalFileName}" (${result.metadata?.fileSizeBytes.toLocaleString()} bytes)`);
        } else {
          log(`[LocalBookImporter] ❌ Failed to ingest "${filePath}": ${result.error}`);
        }
        results.push(result);
      } catch (err: any) {
        results.push({
          sourcePath: filePath,
          success: false,
          error: err.message || String(err),
        });
      }
    }

    return results;
  }

  private async scanPathOrPattern(entryPath: string, collected: Set<string>): Promise<void> {
    try {
      // Strip glob wildcards if checking base directory
      const cleanBase = entryPath.replace(/\/\*\*.*$/, '').replace(/\/\*.*$/, '');
      const stat = await fs.stat(cleanBase).catch(() => null);

      if (stat && stat.isDirectory()) {
        await this.walkDirectory(cleanBase, collected);
        return;
      }

      if (stat && stat.isFile()) {
        if (this.isSupportedFile(cleanBase)) {
          collected.add(path.resolve(cleanBase));
        }
        return;
      }

      // If directory didn't exist directly, try resolving as relative or checking parent
      const resolved = path.resolve(cleanBase);
      const resStat = await fs.stat(resolved).catch(() => null);
      if (resStat && resStat.isDirectory()) {
        await this.walkDirectory(resolved, collected);
      } else if (resStat && resStat.isFile() && this.isSupportedFile(resolved)) {
        collected.add(resolved);
      }
    } catch {
      // Path does not exist or cannot be accessed
    }
  }

  private async walkDirectory(dir: string, collected: Set<string>): Promise<void> {
    try {
      const entries = await fs.readdir(dir, { withFileTypes: true });
      for (const entry of entries) {
        const fullPath = path.join(dir, entry.name);
        if (entry.isDirectory()) {
          // Skip hidden and node_modules directories
          if (!entry.name.startsWith('.') && entry.name !== 'node_modules') {
            await this.walkDirectory(fullPath, collected);
          }
        } else if (entry.isFile() && this.isSupportedFile(entry.name)) {
          collected.add(path.resolve(fullPath));
        }
      }
    } catch {
      // Ignore read errors
    }
  }

  private isSupportedFile(filename: string): boolean {
    const ext = path.extname(filename).toLowerCase();
    return ext in SUPPORTED_EXTENSIONS;
  }

  async importFile(sourcePath: string, outputDir: string): Promise<LocalImportResult> {
    const ext = path.extname(sourcePath).toLowerCase();
    const format = SUPPORTED_EXTENSIONS[ext];

    if (!format) {
      return {
        sourcePath,
        success: false,
        error: `Unsupported file format extension "${ext}"`,
      };
    }

    const buffer = await fs.readFile(sourcePath);
    const rawSha256 = crypto.createHash('sha256').update(buffer).digest('hex');
    const originalFileName = path.basename(sourcePath);

    const safePrefix = rawSha256.slice(0, 12);
    const rawFileName = `${safePrefix}_${originalFileName}`;
    const rawPath = path.join(outputDir, rawFileName);
    const metaPath = path.join(outputDir, `${rawFileName}.meta.json`);

    const metadata: BookSourceMetadata = {
      sourceType: 'local',
      sourcePath: path.resolve(sourcePath),
      retrievedAt: new Date().toISOString(),
      rawSha256,
      fileSizeBytes: buffer.length,
      format,
      originalFileName,
    };

    await fs.writeFile(rawPath, buffer);
    await fs.writeFile(metaPath, JSON.stringify(metadata, null, 2), 'utf-8');

    return {
      sourcePath,
      success: true,
      rawPath,
      metaPath,
      metadata,
    };
  }
}
