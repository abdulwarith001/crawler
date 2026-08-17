import fs from 'node:fs/promises';
import path from 'node:path';
import { WikiDumpArticle, WikiDumpArticleSchema } from '../types/index.js';

export class ShardedWikiWriter {
  private currentShardIndex = 1;
  private currentShardArticleCount = 0;
  private currentShardBuffer: string[] = [];

  constructor(
    private readonly outputDir: string,
    private readonly maxArticlesPerShard = 10000
  ) {}

  public async init(): Promise<void> {
    await fs.mkdir(this.outputDir, { recursive: true });
  }

  public getShardFilename(index: number): string {
    const padded = String(index).padStart(5, '0');
    return `wiki_shard_${padded}.jsonl`;
  }

  public getCurrentShardPath(): string {
    return path.join(this.outputDir, this.getShardFilename(this.currentShardIndex));
  }

  public async appendArticle(article: WikiDumpArticle): Promise<void> {
    article.metadata.shardFile = this.getShardFilename(this.currentShardIndex);
    const line = JSON.stringify(WikiDumpArticleSchema.parse(article));
    this.currentShardBuffer.push(line);
    this.currentShardArticleCount++;

    if (this.currentShardBuffer.length >= 100) {
      await this.flushBuffer();
    }

    if (this.currentShardArticleCount >= this.maxArticlesPerShard) {
      await this.flushBuffer();
      this.currentShardIndex++;
      this.currentShardArticleCount = 0;
    }
  }

  public async flushBuffer(): Promise<void> {
    if (this.currentShardBuffer.length === 0) return;
    const content = this.currentShardBuffer.join('\n') + '\n';
    this.currentShardBuffer = [];
    const shardPath = this.getCurrentShardPath();
    await fs.appendFile(shardPath, content, 'utf-8');
  }

  public async finalize(): Promise<{ totalShards: number; outputDir: string }> {
    await this.flushBuffer();
    return {
      totalShards: this.currentShardIndex,
      outputDir: this.outputDir,
    };
  }
}
