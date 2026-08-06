import fs from 'node:fs/promises';
import path from 'node:path';
import { ValidationResult } from '../types/index.js';

export interface PluginValidationStats {
  total: number;
  accepted: number;
  rejected: number;
}

export interface RejectionReasonStat {
  reason: string;
  count: number;
}

export interface ValidationSummaryReport {
  generatedAt: string;
  totalDocuments: number;
  acceptedDocuments: number;
  rejectedDocuments: number;
  totalWarnings: number;
  totalErrors: number;
  acceptanceRate: string;
  durationMs: number;
  topRejectionReasons: RejectionReasonStat[];
  perPluginStats: Record<string, PluginValidationStats>;
}

/**
 * ValidationReporter Subsystem:
 * Collects document validation outcomes, computes acceptance rates and per-plugin statistics,
 * tracks top rejection reasons, and writes validation-report.json.
 */
export class ValidationReporter {
  private readonly startTime: number = Date.now();
  private totalDocuments = 0;
  private acceptedDocuments = 0;
  private rejectedDocuments = 0;
  private totalWarnings = 0;
  private totalErrors = 0;

  private readonly rejectionReasons: Map<string, number> = new Map();
  private readonly perPluginStats: Map<string, PluginValidationStats> = new Map();

  /**
   * Records a single document's ValidationResult outcome into running statistics.
   *
   * @param result ValidationResult instance
   */
  public recordResult(result: ValidationResult): void {
    this.totalDocuments++;

    const plugin = (result.source || 'unknown').toLowerCase();
    if (!this.perPluginStats.has(plugin)) {
      this.perPluginStats.set(plugin, { total: 0, accepted: 0, rejected: 0 });
    }

    const pStats = this.perPluginStats.get(plugin)!;
    pStats.total++;

    if (result.accepted) {
      this.acceptedDocuments++;
      pStats.accepted++;
    } else {
      this.rejectedDocuments++;
      pStats.rejected++;
    }

    this.totalWarnings += result.warnings.length;
    this.totalErrors += result.errors.length;

    for (const err of result.errors) {
      const current = this.rejectionReasons.get(err) || 0;
      this.rejectionReasons.set(err, current + 1);
    }
  }

  /**
   * Generates complete ValidationSummaryReport object.
   *
   * @returns ValidationSummaryReport object
   */
  public generateReport(): ValidationSummaryReport {
    const durationMs = Date.now() - this.startTime;
    const rate = this.totalDocuments > 0 ? (this.acceptedDocuments / this.totalDocuments) * 100 : 0;

    const topRejectionReasons: RejectionReasonStat[] = Array.from(this.rejectionReasons.entries())
      .map(([reason, count]) => ({ reason, count }))
      .sort((a, b) => b.count - a.count)
      .slice(0, 10);

    const perPluginObject: Record<string, PluginValidationStats> = {};
    for (const [plugin, stats] of this.perPluginStats.entries()) {
      perPluginObject[plugin] = { ...stats };
    }

    return {
      generatedAt: new Date().toISOString(),
      totalDocuments: this.totalDocuments,
      acceptedDocuments: this.acceptedDocuments,
      rejectedDocuments: this.rejectedDocuments,
      totalWarnings: this.totalWarnings,
      totalErrors: this.totalErrors,
      acceptanceRate: `${rate.toFixed(2)}%`,
      durationMs,
      topRejectionReasons,
      perPluginStats: perPluginObject,
    };
  }

  /**
   * Saves the generated report to disk as formatted JSON.
   *
   * @param outputPath Path to output file (e.g. 'output/validation-report.json')
   */
  public async saveReport(outputPath = 'output/validation-report.json'): Promise<string> {
    const report = this.generateReport();
    await fs.mkdir(path.dirname(outputPath), { recursive: true });
    await fs.writeFile(outputPath, JSON.stringify(report, null, 2), 'utf-8');
    return outputPath;
  }
}
