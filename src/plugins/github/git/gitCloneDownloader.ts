import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import fs from 'node:fs/promises';
import path from 'node:path';
import { withRetry } from '../utils/retry.js';

const execFileAsync = promisify(execFile);

/**
 * Options for cloning or updating a repository.
 */
export interface GitCloneOptions {
  owner: string;
  repo: string;
  branch?: string;
  depth: number;
  targetDir: string;
  update: boolean;
}

/**
 * Result of a clone or update operation.
 */
export interface GitCloneResult {
  /** Absolute path to the local repository directory. */
  localPath: string;
  /** True if a fresh clone was performed; false if an existing clone was updated/reused. */
  cloned: boolean;
  /** The branch that was checked out. */
  branch: string;
  /** HEAD commit SHA after the operation. */
  commitSha: string;
}

/**
 * GitCloneDownloader Responsibility:
 * Encapsulates all Git CLI operations for cloning and updating repositories.
 * No git implementation details are exposed beyond this module.
 */
export class GitCloneDownloader {
  private readonly retryAttempts: number;

  constructor(retryAttempts: number = 3) {
    this.retryAttempts = retryAttempts;
  }

  /**
   * Clones a repository or updates an existing local clone.
   *
   * @param options Clone configuration
   * @returns GitCloneResult with local path, branch, and commit SHA
   */
  public async clone(options: GitCloneOptions): Promise<GitCloneResult> {
    const { owner, repo, branch, depth, targetDir, update } = options;
    const repoDir = path.join(targetDir, `${owner}_${repo}`);
    const repoUrl = `https://github.com/${owner}/${repo}.git`;

    const exists = await this.isExistingRepo(repoDir);

    if (exists && update) {
      await this.updateRepository(repoDir, branch, depth);
      const commitSha = await this.getHeadSha(repoDir);
      const resolvedBranch = branch || await this.getCurrentBranch(repoDir);
      return { localPath: repoDir, cloned: false, branch: resolvedBranch, commitSha };
    }

    if (exists && !update) {
      const commitSha = await this.getHeadSha(repoDir);
      const resolvedBranch = branch || await this.getCurrentBranch(repoDir);
      return { localPath: repoDir, cloned: false, branch: resolvedBranch, commitSha };
    }

    // Fresh clone
    await fs.mkdir(targetDir, { recursive: true });
    await this.cloneRepository(repoUrl, repoDir, branch, depth);
    const commitSha = await this.getHeadSha(repoDir);
    const resolvedBranch = branch || await this.getCurrentBranch(repoDir);
    return { localPath: repoDir, cloned: true, branch: resolvedBranch, commitSha };
  }

  /**
   * Gets the HEAD commit SHA for a local repository.
   */
  public async getHeadSha(repoDir: string): Promise<string> {
    const { stdout } = await execFileAsync('git', ['rev-parse', 'HEAD'], { cwd: repoDir });
    return stdout.trim();
  }

  /**
   * Checks whether git is available on the system PATH.
   */
  public static async isGitAvailable(): Promise<boolean> {
    try {
      await execFileAsync('git', ['--version']);
      return true;
    } catch {
      return false;
    }
  }

  /**
   * Checks if a directory is an existing git repository.
   */
  private async isExistingRepo(repoDir: string): Promise<boolean> {
    try {
      const gitDir = path.join(repoDir, '.git');
      const stat = await fs.stat(gitDir);
      return stat.isDirectory();
    } catch {
      return false;
    }
  }

  /**
   * Performs a fresh shallow clone.
   */
  private async cloneRepository(
    repoUrl: string,
    repoDir: string,
    branch: string | undefined,
    depth: number
  ): Promise<void> {
    const args = ['clone', '--depth', String(depth), '--single-branch'];
    if (branch) {
      args.push('--branch', branch);
    }
    args.push(repoUrl, repoDir);

    await withRetry(
      () => execFileAsync('git', args, { maxBuffer: 50 * 1024 * 1024 }),
      {
        maxAttempts: this.retryAttempts,
        baseDelayMs: 2000,
        label: `git clone ${repoUrl}`,
      }
    );
  }

  /**
   * Updates an existing repository: fetch latest + reset to remote HEAD.
   */
  private async updateRepository(
    repoDir: string,
    branch: string | undefined,
    depth: number
  ): Promise<void> {
    const resolvedBranch = branch || await this.getCurrentBranch(repoDir);

    await withRetry(
      async () => {
        await execFileAsync(
          'git', ['fetch', '--depth', String(depth), 'origin', resolvedBranch],
          { cwd: repoDir, maxBuffer: 50 * 1024 * 1024 }
        );
      },
      {
        maxAttempts: this.retryAttempts,
        baseDelayMs: 2000,
        label: `git fetch ${repoDir}`,
      }
    );

    await execFileAsync(
      'git', ['reset', '--hard', `origin/${resolvedBranch}`],
      { cwd: repoDir }
    );
  }

  /**
   * Safely deletes a local cloned repository directory.
   */
  public async removeClone(localPath: string): Promise<void> {
    try {
      await fs.rm(localPath, { recursive: true, force: true });
    } catch (err) {
      console.warn(`[GitCloneDownloader Warning] Failed to delete cloned repository at "${localPath}":`, err);
    }
  }

  /**
   * Gets the current branch name of the local repo.
   */
  private async getCurrentBranch(repoDir: string): Promise<string> {
    try {
      const { stdout } = await execFileAsync(
        'git', ['rev-parse', '--abbrev-ref', 'HEAD'],
        { cwd: repoDir }
      );
      return stdout.trim() || 'main';
    } catch {
      return 'main';
    }
  }
}
