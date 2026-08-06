import fs from 'node:fs/promises';
import path from 'node:path';
import { StackOverflowConfig } from '../config/stackConfig.js';
import { ITagCache, TagCheckpoint } from './cacheInterface.js';

/**
 * FsTagCache Subsystem:
 * Manages resumable tag checkpoints stored at .cache/stackoverflow/{tag}_checkpoint.json.
 */
export class FsTagCache implements ITagCache {
  private readonly cacheDir: string;

  constructor(config: StackOverflowConfig) {
    this.cacheDir = config.cacheDir;
  }

  /**
   * Generates sanitized checkpoint file path for a tag.
   */
  private getFilePath(tag: string): string {
    const slug = tag.toLowerCase().replace(/[^a-z0-9]/g, '_');
    return path.join(this.cacheDir, `${slug}_checkpoint.json`);
  }

  /**
   * Retrieves an existing checkpoint for a given tag.
   *
   * @param tag Tag name (e.g. "reactjs")
   * @returns TagCheckpoint object or null if not found
   */
  public async getCheckpoint(tag: string): Promise<TagCheckpoint | null> {
    const filePath = this.getFilePath(tag);
    try {
      const content = await fs.readFile(filePath, 'utf-8');
      return JSON.parse(content) as TagCheckpoint;
    } catch {
      return null;
    }
  }

  /**
   * Persists tag checkpoint state to disk.
   *
   * @param checkpoint TagCheckpoint state object
   */
  public async saveCheckpoint(checkpoint: TagCheckpoint): Promise<void> {
    const filePath = this.getFilePath(checkpoint.tag);
    await fs.mkdir(this.cacheDir, { recursive: true });
    await fs.writeFile(filePath, JSON.stringify(checkpoint, null, 2), 'utf-8');
  }

  /**
   * Removes tag checkpoint file upon successful collection completion.
   *
   * @param tag Tag name
   */
  public async clearCheckpoint(tag: string): Promise<void> {
    const filePath = this.getFilePath(tag);
    try {
      await fs.unlink(filePath);
    } catch {
      // Ignore if file doesn't exist
    }
  }
}
