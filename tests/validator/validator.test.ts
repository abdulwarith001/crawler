import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import { Validator } from '../../src/validator/validator.js';

describe('Validator Master Orchestrator Integration Tests', () => {
  const testTransformedDir = 'output/test_validator_transformed';
  const testValidatedDir = 'output/test_validator_validated';
  const testReportPath = 'output/test_validator_report.json';

  beforeEach(async () => {
    await fs.rm(testTransformedDir, { recursive: true, force: true });
    await fs.rm(testValidatedDir, { recursive: true, force: true });
    await fs.rm(testReportPath, { force: true });
  });

  afterEach(async () => {
    await fs.rm(testTransformedDir, { recursive: true, force: true });
    await fs.rm(testValidatedDir, { recursive: true, force: true });
    await fs.rm(testReportPath, { force: true });
  });

  it('should validate single document object correctly using default rules', async () => {
    const validator = new Validator();
    const doc = {
      id: 'doc-100',
      source: 'github',
      title: 'index.ts',
      text: 'export const value = 42; // Clean document text body',
      metadata: { language: 'typescript' },
    };

    const result = await validator.validateDocument(doc, 'github');
    expect(result.accepted).toBe(true);
    expect(result.errors).toHaveLength(0);
  });

  it('should scan transformed JSONL directory, validate documents, and export report', async () => {
    await fs.mkdir(testTransformedDir, { recursive: true });

    const githubLines = [
      JSON.stringify({
        id: 'doc-gh-1',
        source: 'github',
        title: 'main.ts',
        text: 'export function run() { console.log("running"); }',
        metadata: { language: 'typescript' },
      }),
      JSON.stringify({
        id: 'doc-gh-2',
        source: 'github',
        title: 'app.min.js',
        text: 'minified content here',
      }),
    ].join('\n');

    await fs.writeFile(path.join(testTransformedDir, 'github.jsonl'), githubLines, 'utf-8');

    const validator = new Validator({ reportOutputPath: testReportPath });
    const logs: string[] = [];

    const report = await validator.validateTransformedDatasets(testTransformedDir, testValidatedDir, (msg) => logs.push(msg));

    expect(report.totalDocuments).toBe(2);
    expect(report.acceptedDocuments).toBe(1);
    expect(report.rejectedDocuments).toBe(1);
    expect(report.acceptanceRate).toBe('50.00%');

    const reportExists = await fs.stat(testReportPath).then(() => true).catch(() => false);
    expect(reportExists).toBe(true);
  });
});
