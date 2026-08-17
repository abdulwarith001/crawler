import type { RawWarcRecord } from '../types/index.js';

export class WarcStreamParser {
  /**
   * Parses an async line stream of a WET file into RawWarcRecord objects.
   * Streams record-by-record with constant O(1) memory usage.
   */
  public static async *parseRecords(lines: AsyncIterable<string>): AsyncGenerator<RawWarcRecord, void, unknown> {
    let currentHeaders: Record<string, string> = {};
    let isHeaderSection = false;
    let payloadLines: string[] = [];

    for await (const line of lines) {
      const trimmed = line.trimEnd();

      if (trimmed.startsWith('WARC/1.0')) {
        // Yield previous record if it is a conversion/text payload
        if (currentHeaders['warc-type'] === 'conversion' && currentHeaders['warc-target-uri'] && payloadLines.length > 0) {
          const payload = payloadLines.join('\n').trim();
          if (payload.length > 0) {
            yield {
              warcType: currentHeaders['warc-type'],
              targetUri: currentHeaders['warc-target-uri'],
              warcDate: currentHeaders['warc-date'] || new Date().toISOString(),
              recordId: currentHeaders['warc-record-id'] || `urn:uuid:${Math.random().toString(36).slice(2)}`,
              contentLength: Number(currentHeaders['content-length'] || payload.length),
              payload,
            };
          }
        }

        // Reset for next record
        currentHeaders = {};
        payloadLines = [];
        isHeaderSection = true;
        continue;
      }

      if (isHeaderSection) {
        if (trimmed.length === 0) {
          // Empty line indicates end of headers, start of payload
          isHeaderSection = false;
          continue;
        }

        const colonIdx = trimmed.indexOf(':');
        if (colonIdx > 0) {
          const key = trimmed.slice(0, colonIdx).trim().toLowerCase();
          const val = trimmed.slice(colonIdx + 1).trim();
          currentHeaders[key] = val;
        }
      } else {
        payloadLines.push(trimmed);
      }
    }

    // Yield final record if pending
    if (currentHeaders['warc-type'] === 'conversion' && currentHeaders['warc-target-uri'] && payloadLines.length > 0) {
      const payload = payloadLines.join('\n').trim();
      if (payload.length > 0) {
        yield {
          warcType: currentHeaders['warc-type'],
          targetUri: currentHeaders['warc-target-uri'],
          warcDate: currentHeaders['warc-date'] || new Date().toISOString(),
          recordId: currentHeaders['warc-record-id'] || `urn:uuid:${Math.random().toString(36).slice(2)}`,
          contentLength: Number(currentHeaders['content-length'] || payload.length),
          payload,
        };
      }
    }
  }
}
