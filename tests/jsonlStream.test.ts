import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import { JsonlStreamWriter, JsonlStreamReader } from '../src/storage/jsonlStream.js';

describe('JsonlStreamWriter & JsonlStreamReader', () => {
  const tmpDir = path.join(process.cwd(), 'tests', 'jsonl_stream_tmp');
  const jsonlFile = path.join(tmpDir, 'data.jsonl');

  beforeEach(async () => {
    try {
      await fs.rm(tmpDir, { recursive: true, force: true });
    } catch {
      // Ignore
    }
  });

  afterEach(async () => {
    try {
      await fs.rm(tmpDir, { recursive: true, force: true });
    } catch {
      // Ignore
    }
  });

  it('should stream records to disk line-by-line and read them back line-by-line', async () => {
    const writer = new JsonlStreamWriter(jsonlFile);
    await writer.init();

    writer.writeRecord({ id: 1, text: 'First line' });
    writer.writeRecord({ id: 2, text: 'Second line' });
    await writer.close();

    const reader = new JsonlStreamReader(jsonlFile);
    const records = await reader.readAll();

    expect(records.length).toBe(2);
    expect(records[0].id).toBe(1);
    expect(records[1].text).toBe('Second line');
  });

  it('should stream lines using AsyncGenerator for constant RAM usage', async () => {
    const writer = new JsonlStreamWriter(jsonlFile);
    await writer.init();

    for (let i = 1; i <= 5; i++) {
      writer.writeRecord({ count: i });
    }
    await writer.close();

    const reader = new JsonlStreamReader(jsonlFile);
    let countSum = 0;

    for await (const record of reader.readLines<{ count: number }>()) {
      countSum += record.count;
    }

    expect(countSum).toBe(15);
  });
});
