import { describe, it, expect, vi, beforeEach } from 'vitest';
import { GitCloneDownloader } from '../../src/plugins/github/git/gitCloneDownloader.js';

describe('GitCloneDownloader', () => {
  it('should check if git is available', async () => {
    const available = await GitCloneDownloader.isGitAvailable();
    // On most dev machines and CI, git should be available
    expect(typeof available).toBe('boolean');
  });

  it('should construct with default retry attempts', () => {
    const downloader = new GitCloneDownloader();
    expect(downloader).toBeInstanceOf(GitCloneDownloader);
  });

  it('should construct with custom retry attempts', () => {
    const downloader = new GitCloneDownloader(5);
    expect(downloader).toBeInstanceOf(GitCloneDownloader);
  });
});
