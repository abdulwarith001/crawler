import fs from 'node:fs/promises';
import path from 'node:path';
import { DevDocsTransformerConfig } from '../config/transformerConfig.js';
import { ExtractedDevDocsDataset, ExtractedDevDocsDatasetSchema } from '../../../extractors/devdocs/types/index.js';
import { TransformedDevDocsDocument, TransformedDevDocsDocumentSchema } from '../types/index.js';

export class DevDocsJSONLWriter {
  constructor(private readonly config: DevDocsTransformerConfig) {}

  public async initOutputFile(filePath = this.config.outputFile): Promise<void> {
    await fs.mkdir(path.dirname(filePath), { recursive: true });
    if (this.config.overwrite) {
      await fs.writeFile(filePath, '', 'utf-8');
    }
  }

  public async listExtractedDatasets(): Promise<string[]> {
    try {
      const files = await fs.readdir(this.config.inputDir);
      return files
        .filter((f) => f.endsWith('.json'))
        .map((f) => path.join(this.config.inputDir, f));
    } catch {
      return [];
    }
  }

  public async readExtractedDataset(filePath: string): Promise<ExtractedDevDocsDataset> {
    const raw = await fs.readFile(filePath, 'utf-8');
    return ExtractedDevDocsDatasetSchema.parse(JSON.parse(raw));
  }

  public async writeBatchJSONL(
    documents: TransformedDevDocsDocument[],
    filePath = this.config.outputFile
  ): Promise<number> {
    if (documents.length === 0) return 0;
    const lines = documents
      .map((doc) => JSON.stringify(TransformedDevDocsDocumentSchema.parse(doc)))
      .join('\n') + '\n';

    await fs.mkdir(path.dirname(filePath), { recursive: true });
    await fs.appendFile(filePath, lines, 'utf-8');
    return documents.length;
  }
}
