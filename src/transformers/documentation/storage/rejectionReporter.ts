import fs from 'node:fs/promises';
import { createWriteStream, WriteStream } from 'node:fs';
import path from 'node:path';

export interface RejectionEvent {
  source: string;
  title: string;
  url: string;
  reason: string;
  sectionsFound: number;
  sectionsAccepted: number;
  codeBlocksFound: number;
  timestamp: string;
}

export interface RejectionSummaryReport {
  generatedAt: string;
  totalRejections: number;
  reasonsBreakdown: Record<string, number>;
  rejectedFile: string;
}

/**
 * RejectionReporter Subsystem:
 * Logs rejected documentation records line-by-line to output/rejected/documentation_rejected.jsonl
 * and generates a summary audit report in output/rejected/rejection-report.json.
 */
export class RejectionReporter {
  private readonly outputDir: string;
  private readonly rejectionLogPath: string;
  private readonly summaryReportPath: string;
  private writeStream: WriteStream | null = null;
  private totalRejections = 0;
  private readonly reasonsCount = new Map<string, number>();

  constructor(outputDir = 'output/rejected') {
    this.outputDir = outputDir;
    this.rejectionLogPath = path.join(outputDir, 'documentation_rejected.jsonl');
    this.summaryReportPath = path.join(outputDir, 'rejection-report.json');
  }

  /**
   * Initializes output directory and file write stream.
   */
  public async init(): Promise<void> {
    await fs.mkdir(this.outputDir, { recursive: true });
    this.writeStream = createWriteStream(this.rejectionLogPath, { flags: 'a', encoding: 'utf-8' });
  }

  /**
   * Records a document rejection event.
   */
  public recordRejection(event: RejectionEvent): void {
    this.totalRejections++;
    const count = this.reasonsCount.get(event.reason) || 0;
    this.reasonsCount.set(event.reason, count + 1);

    if (this.writeStream) {
      this.writeStream.write(JSON.stringify(event) + '\n');
    }
  }

  /**
   * Finalizes write streams and outputs summary report JSON.
   */
  public async finalize(): Promise<RejectionSummaryReport> {
    if (this.writeStream) {
      await new Promise<void>((resolve) => {
        this.writeStream!.end(() => resolve());
      });
      this.writeStream = null;
    }

    const reasonsObject: Record<string, number> = {};
    for (const [reason, count] of this.reasonsCount.entries()) {
      reasonsObject[reason] = count;
    }

    const report: RejectionSummaryReport = {
      generatedAt: new Date().toISOString(),
      totalRejections: this.totalRejections,
      reasonsBreakdown: reasonsObject,
      rejectedFile: this.rejectionLogPath,
    };

    await fs.mkdir(path.dirname(this.summaryReportPath), { recursive: true });
    await fs.writeFile(this.summaryReportPath, JSON.stringify(report, null, 2), 'utf-8');

    return report;
  }
}
