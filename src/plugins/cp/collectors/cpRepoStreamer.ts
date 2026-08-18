import axios from 'axios';
import AdmZip from 'adm-zip';
import { CpRepoRef } from '../config/cpConfig.js';
import { RawCpProblem, RawCpProblemSchema } from '../types/index.js';

export interface StreamedRepoResult {
  repoName: string;
  totalFiles: number;
  estimatedTokens: number;
  problems: RawCpProblem[];
}

export class CpRepoStreamer {
  private readonly validExtensions = new Set([
    '.py', '.cpp', '.c', '.hpp', '.h', '.cc', '.cxx',
    '.java', '.rs', '.go', '.ts', '.js', '.md', '.markdown',
    '.kt', '.scala', '.swift', '.rb', '.cs'
  ]);

  private readonly excludedDirs = [
    'node_modules', '.git', '.github', 'dist', 'build', 'target',
    'bin', 'obj', '.vscode', '.idea', 'vendor', '__pycache__'
  ];

  /**
   * Downloads and extracts algorithmic files from a GitHub repository zipball.
   */
  public async streamRepository(
    ref: CpRepoRef,
    timeoutMs = 60000,
    onProgress?: (msg: string) => void
  ): Promise<StreamedRepoResult> {
    const repoName = `${ref.owner}/${ref.repo}`;
    const log = (msg: string) => (onProgress ? onProgress(msg) : console.log(msg));

    const problems: RawCpProblem[] = [];
    let totalFiles = 0;
    let estimatedTokens = 0;

    // Direct GitHub codeload URL (bypasses API rate limits)
    const downloadUrls = [
      `https://codeload.github.com/${ref.owner}/${ref.repo}/zip/refs/heads/${ref.branch}`,
      `https://github.com/${ref.owner}/${ref.repo}/archive/refs/heads/${ref.branch}.zip`,
    ];

    let buffer: Buffer | null = null;

    for (const url of downloadUrls) {
      try {
        log(`  🌐 Downloading archive: ${repoName} (${ref.branch})...`);
        const resp = await axios.get<ArrayBuffer>(url, {
          responseType: 'arraybuffer',
          timeout: timeoutMs,
          headers: {
            'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko)',
          },
        });

        if (resp.status === 200 && resp.data && resp.data.byteLength > 100) {
          buffer = Buffer.from(resp.data);
          log(`  📦 Archive downloaded (${(buffer.length / (1024 * 1024)).toFixed(2)} MB). Unpacking in memory...`);
          break;
        }
      } catch (err: any) {
        log(`  ⚠️ Failed downloading ${url} (${err?.message || 'Error'}). Trying fallback...`);
      }
    }

    if (!buffer) {
      log(`  ❌ Unable to download archive for ${repoName}. Skipping.`);
      return { repoName, totalFiles: 0, estimatedTokens: 0, problems: [] };
    }

    try {
      const zip = new AdmZip(buffer);
      const zipEntries = zip.getEntries();

      for (const entry of zipEntries) {
        if (entry.isDirectory) continue;

        const entryPath = entry.entryName;
        // Strip top-level zip folder (e.g. "Python-master/")
        const parts = entryPath.split('/');
        parts.shift();
        const relPath = parts.join('/');

        if (!relPath) continue;

        // Skip excluded directories
        const isExcluded = this.excludedDirs.some((d) => entryPath.includes(`/${d}/`) || entryPath.startsWith(`${d}/`));
        if (isExcluded) continue;

        // Check file extension
        const ext = `.${relPath.split('.').pop()?.toLowerCase() || ''}`;
        if (!this.validExtensions.has(ext)) continue;

        let content = '';
        try {
          content = entry.getData().toString('utf-8');
        } catch {
          continue;
        }

        // Validate text content
        if (!content || content.length < 100 || content.length > 500000) continue;
        // Check for binary null bytes
        if (content.includes('\0')) continue;

        const fileName = relPath.split('/').pop() || relPath;
        const id = `cp-${ref.owner.toLowerCase()}-${ref.repo.toLowerCase()}-${relPath.replace(/[^a-zA-Z0-9]/g, '_')}`;

        const tokens = Math.ceil(content.length / 4);
        totalFiles++;
        estimatedTokens += tokens;

        problems.push(
          RawCpProblemSchema.parse({
            id,
            source: 'cses', // schema union compatibility
            title: `${ref.repo}: ${fileName}`,
            category: ref.category,
            url: `https://github.com/${ref.owner}/${ref.repo}/blob/${ref.branch}/${relPath}`,
            description: `Algorithmic implementation of ${fileName} from ${repoName}`,
            solutionEditorial: content,
            codeSnippets: [
              {
                language: ext.replace('.', '') || 'text',
                code: content,
              },
            ],
            tags: [ref.repo.toLowerCase(), ref.category.toLowerCase(), ext.replace('.', ''), 'algorithms', 'competitive-programming'],
            crawledAt: new Date().toISOString(),
          })
        );
      }

      log(`  ✅ Extracted ${totalFiles.toLocaleString()} files (~${(estimatedTokens / 1_000_000).toFixed(2)}M tokens) from ${repoName}`);
    } catch (err: any) {
      log(`  ❌ Failed parsing zip archive for ${repoName}: ${err?.message}`);
    }

    return {
      repoName,
      totalFiles,
      estimatedTokens,
      problems,
    };
  }
}
