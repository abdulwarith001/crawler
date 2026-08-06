import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import { ValidationReporter } from '../../src/validator/reports/reporter.js';

describe('ValidationReporter Subsystem', () => {
  const testReportPath = 'output/test_validation_report.json';

  beforeEach(async () => {
    await fs.rm(testReportPath, { force: true });
  });

  afterEach(async () => {
    await fs.rm(testReportPath, { force: true });
  });

  it('should calculate acceptance rate, per-plugin statistics, and top rejection reasons', async () => {
    const reporter = new ValidationReporter();

    reporter.recordResult({
      accepted: true,
      source: 'github',
      errors: [],
      warnings: [],
      info: [],
    });

    reporter.recordResult({
      accepted: false,
      source: 'github',
      errors: ['[GitHubGeneratedCodeRule] Minified file rejected'],
      warnings: [],
      info: [],
    });

    reporter.recordResult({
      accepted: true,
      source: 'documentation',
      errors: [],
      warnings: [],
      info: [],
    });

    const report = reporter.generateReport();

    expect(report.totalDocuments).toBe(3);
    expect(report.acceptedDocuments).toBe(2);
    expect(report.rejectedDocuments).toBe(1);
    expect(report.acceptanceRate).toBe('66.67%');
    expect(report.perPluginStats.github).toEqual({ total: 2, accepted: 1, rejected: 1 });
    expect(report.perPluginStats.documentation).toEqual({ total: 1, accepted: 1, rejected: 0 });
    expect(report.topRejectionReasons[0].reason).toContain('Minified file rejected');
    expect(report.topRejectionReasons[0].count).toBe(1);
  });

  it('should save formatted report to disk', async () => {
    const reporter = new ValidationReporter();
    reporter.recordResult({
      accepted: true,
      source: 'wikipedia',
      errors: [],
      warnings: [],
      info: [],
    });

    const writtenPath = await reporter.saveReport(testReportPath);
    expect(writtenPath).toBe(testReportPath);

    const fileContent = await fs.readFile(writtenPath, 'utf-8');
    const parsed = JSON.parse(fileContent);
    expect(parsed.totalDocuments).toBe(1);
    expect(parsed.perPluginStats.wikipedia.accepted).toBe(1);
  });
});
