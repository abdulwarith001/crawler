import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import { DiskFileReader } from '../../src/plugins/github/reader/fileReader.js';
import { ScannedFile } from '../../src/plugins/github/scanner/repositoryScanner.js';

describe('DiskFileReader', () => {
  const testDir = path.join(process.cwd(), '.test-reader');
  const reader = new DiskFileReader(2);

  beforeEach(async () => {
    await fs.mkdir(path.join(testDir, 'src'), { recursive: true });

    await fs.writeFile(
      path.join(testDir, 'src', 'index.ts'),
      'export const hello = "world";\n'
    );
    await fs.writeFile(
      path.join(testDir, 'src', 'utils.py'),
      'def greet():\r\n    return "hello"\r\n'
    );
    await fs.writeFile(
      path.join(testDir, 'readme.md'),
      '# Test\nThis is a test.\n'
    );
  });

  afterEach(async () => {
    await fs.rm(testDir, { recursive: true, force: true });
  });

  function makeScannedFile(relativePath: string, sizeBytes: number): ScannedFile {
    return {
      path: relativePath,
      absolutePath: path.join(testDir, relativePath),
      sizeBytes,
    };
  }

  it('should read files and return RawFile objects with correct structure', async () => {
    const files: ScannedFile[] = [
      makeScannedFile('src/index.ts', 30),
      makeScannedFile('readme.md', 25),
    ];

    const result = await reader.readFiles(testDir, files);

    expect(result).toHaveLength(2);
    expect(result[0].path).toBe('src/index.ts');
    expect(result[0].content).toContain('export const hello');
    expect(result[0].language).toBe('TypeScript');
    expect(result[0].sizeBytes).toBe(30);

    expect(result[1].path).toBe('readme.md');
    expect(result[1].language).toBe('Markdown');
  });

  it('should normalize CRLF line endings to LF', async () => {
    const files: ScannedFile[] = [
      makeScannedFile('src/utils.py', 30),
    ];

    const result = await reader.readFiles(testDir, files);

    expect(result).toHaveLength(1);
    expect(result[0].content).not.toContain('\r\n');
    expect(result[0].content).toContain('\n');
    expect(result[0].language).toBe('Python');
  });

  it('should call onProgress callback for each file', async () => {
    const files: ScannedFile[] = [
      makeScannedFile('src/index.ts', 30),
      makeScannedFile('readme.md', 25),
    ];

    const progressCalls: [number, number, string][] = [];
    await reader.readFiles(testDir, files, (completed, total, filePath) => {
      progressCalls.push([completed, total, filePath]);
    });

    expect(progressCalls).toHaveLength(2);
    expect(progressCalls.some(([_, total]) => total === 2)).toBe(true);
  });

  it('should skip binary files detected by content inspection', async () => {
    // Write a file with null bytes (binary)
    const binaryContent = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x00, 0x00, 0x01, 0x02]);
    await fs.writeFile(path.join(testDir, 'image.dat'), binaryContent);

    const files: ScannedFile[] = [
      makeScannedFile('image.dat', binaryContent.length),
      makeScannedFile('src/index.ts', 30),
    ];

    const result = await reader.readFiles(testDir, files);

    // Binary file should be skipped
    expect(result).toHaveLength(1);
    expect(result[0].path).toBe('src/index.ts');
  });

  it('should gracefully handle missing files', async () => {
    const files: ScannedFile[] = [
      makeScannedFile('nonexistent.ts', 0),
      makeScannedFile('src/index.ts', 30),
    ];

    const result = await reader.readFiles(testDir, files);

    expect(result).toHaveLength(1);
    expect(result[0].path).toBe('src/index.ts');
  });
});
