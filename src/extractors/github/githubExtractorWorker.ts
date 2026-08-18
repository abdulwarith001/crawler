import '../../utils/polyfill.js';
import { parentPort } from 'node:worker_threads';
import { LanguageDetector } from './classification/languageDetector.js';
import { FileTypeClassifier } from './classification/fileTypeClassifier.js';
import { RepoClassifier } from './classification/repoClassifier.js';
import {
  ExtractedFile,
  ExtractedRepoDataset,
  RepoStatistics,
} from './types/index.js';

const languageDetector = new LanguageDetector();
const fileTypeClassifier = new FileTypeClassifier();
const repoClassifier = new RepoClassifier();

if (parentPort) {
  parentPort.on('message', (msg: { id: number; rawRepoItem: any; filename: string }) => {
    try {
      const { id, rawRepoItem, filename } = msg;

      let owner = rawRepoItem.owner;
      let repo = rawRepoItem.repo;

      if (!owner || !repo) {
        if (typeof rawRepoItem.repository === 'string' && rawRepoItem.repository.includes('/')) {
          const parts = rawRepoItem.repository.split('/');
          owner = parts[0];
          repo = parts[1];
        }
      }

      if (!owner || !repo || !Array.isArray(rawRepoItem.files)) {
        parentPort?.postMessage({ id, status: 'skip' });
        return;
      }

      const extractedFiles: ExtractedFile[] = [];
      let totalSizeBytes = 0;

      const stats: RepoStatistics = {
        totalFiles: 0,
        sourceFiles: 0,
        testFiles: 0,
        configFiles: 0,
        docFiles: 0,
        exampleFiles: 0,
        scriptFiles: 0,
        assetFiles: 0,
        generatedFiles: 0,
        binaryFiles: 0,
        unknownFiles: 0,
        totalSizeBytes: 0,
      };

      for (const file of rawRepoItem.files) {
        const filePath: string = file.path || file.name || '';
        const rawContent: string = file.content || '';
        const size: number = file.size || file.sizeBytes || Buffer.byteLength(rawContent, 'utf-8');

        const language = languageDetector.detectLanguage(filePath);
        const fileType = fileTypeClassifier.classify(filePath);
        const extension = filePath.includes('.') ? `.${filePath.split('.').pop()}` : '';

        extractedFiles.push({
          path: filePath,
          language,
          extension,
          type: fileType,
          size,
          content: rawContent,
        });

        totalSizeBytes += size;
        stats.totalFiles++;

        switch (fileType) {
          case 'source':
            stats.sourceFiles++;
            break;
          case 'test':
            stats.testFiles++;
            break;
          case 'configuration':
            stats.configFiles++;
            break;
          case 'documentation':
            stats.docFiles++;
            break;
          case 'example':
            stats.exampleFiles++;
            break;
          case 'script':
            stats.scriptFiles++;
            break;
          case 'asset':
            stats.assetFiles++;
            break;
          case 'generated':
            stats.generatedFiles++;
            break;
          case 'binary':
            stats.binaryFiles++;
            break;
          default:
            stats.unknownFiles++;
            break;
        }
      }

      stats.totalSizeBytes = totalSizeBytes;
      const metadata = repoClassifier.classify(owner, repo, extractedFiles);

      const dataset: ExtractedRepoDataset = {
        repository: metadata,
        statistics: stats,
        files: extractedFiles,
        extractedAt: new Date().toISOString(),
      };

      parentPort?.postMessage({ id, status: 'success', dataset });
    } catch (err: any) {
      parentPort?.postMessage({ id: msg.id, status: 'error', error: err?.message || String(err) });
    }
  });
}
