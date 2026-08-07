import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import { RepositoryScanner } from '../../src/plugins/github/scanner/repositoryScanner.js';

describe('RepositoryScanner', () => {
  const testDir = path.join(process.cwd(), '.test-scanner');
  const scanner = new RepositoryScanner();

  beforeEach(async () => {
    // Create a realistic test directory structure
    await fs.mkdir(path.join(testDir, 'src', 'components'), { recursive: true });
    await fs.mkdir(path.join(testDir, 'lib'), { recursive: true });
    await fs.mkdir(path.join(testDir, '.git', 'objects'), { recursive: true });

    await fs.writeFile(path.join(testDir, 'src', 'index.ts'), 'export {};\n');
    await fs.writeFile(path.join(testDir, 'src', 'components', 'button.tsx'), '<Button />\n');
    await fs.writeFile(path.join(testDir, 'lib', 'utils.js'), 'module.exports = {};\n');
    await fs.writeFile(path.join(testDir, 'package.json'), '{"name": "test"}\n');
    await fs.writeFile(path.join(testDir, '.git', 'config'), 'git config\n');
  });

  afterEach(async () => {
    await fs.rm(testDir, { recursive: true, force: true });
  });

  it('should recursively discover all files', async () => {
    const files = await scanner.scan(testDir);

    const paths = files.map((f) => f.path).sort();
    expect(paths).toContain('src/index.ts');
    expect(paths).toContain('src/components/button.tsx');
    expect(paths).toContain('lib/utils.js');
    expect(paths).toContain('package.json');
  });

  it('should always skip .git directory', async () => {
    const files = await scanner.scan(testDir);
    const paths = files.map((f) => f.path);
    expect(paths.some((p) => p.includes('.git'))).toBe(false);
  });

  it('should include sizeBytes for each file', async () => {
    const files = await scanner.scan(testDir);
    for (const file of files) {
      expect(file.sizeBytes).toBeGreaterThan(0);
    }
  });

  it('should include absolute paths', async () => {
    const files = await scanner.scan(testDir);
    for (const file of files) {
      expect(path.isAbsolute(file.absolutePath)).toBe(true);
    }
  });

  it('should respect .gitignore when option is enabled', async () => {
    await fs.writeFile(path.join(testDir, '.gitignore'), 'lib/\n');
    const files = await scanner.scan(testDir, { respectGitIgnore: true });
    const paths = files.map((f) => f.path);
    expect(paths.some((p) => p.startsWith('lib/'))).toBe(false);
    expect(paths).toContain('src/index.ts');
  });

  it('should not filter by .gitignore when option is disabled', async () => {
    await fs.writeFile(path.join(testDir, '.gitignore'), 'lib/\n');
    const files = await scanner.scan(testDir, { respectGitIgnore: false });
    const paths = files.map((f) => f.path);
    expect(paths).toContain('lib/utils.js');
  });
});
