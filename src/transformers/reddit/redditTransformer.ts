import fs from 'fs/promises';
import path from 'path';
import type { ExtractedRedditThread } from '../../extractors/reddit/parsers/threadParser.js';
import { RedditDocumentBuilder, TransformedRedditDocument } from './documentBuilder.js';

export class RedditTransformer {
  private extractedDir: string;
  private outputDir: string;

  constructor(
    configOrExtractedDir?: { extractedDir?: string; outputDir?: string } | string,
    outputDir?: string
  ) {
    if (typeof configOrExtractedDir === 'object' && configOrExtractedDir !== null) {
      this.extractedDir = configOrExtractedDir.extractedDir || 'output/extracted/reddit';
      this.outputDir = configOrExtractedDir.outputDir || 'output/transformed/reddit';
    } else {
      this.extractedDir = (typeof configOrExtractedDir === 'string' ? configOrExtractedDir : undefined) || 'output/extracted/reddit';
      this.outputDir = outputDir || 'output/transformed/reddit';
    }
  }

  public async transformAll(
    log: (msg: string) => void = console.log
  ): Promise<number> {
    log(`[REDDIT TRANSFORMER] 🚀 Starting Reddit transformation from "${this.extractedDir}" -> "${this.outputDir}"...`);
    await fs.mkdir(this.outputDir, { recursive: true });

    const files = await fs.readdir(this.extractedDir);
    const jsonlFiles = files.filter((f) => f.endsWith('.jsonl'));

    if (jsonlFiles.length === 0) {
      log(`[REDDIT TRANSFORMER] ⚠️ No JSONL files found in "${this.extractedDir}".`);
      return 0;
    }

    let totalTransformed = 0;
    let totalChars = 0;
    let totalWords = 0;
    let totalTokens = 0;
    const allTransformedDocs: string[] = [];
    const subredditReports: Array<{
      subreddit: string;
      docs: number;
      words: number;
      tokens: number;
    }> = [];

    for (const file of jsonlFiles) {
      const filePath = path.join(this.extractedDir, file);
      const content = await fs.readFile(filePath, 'utf-8');
      const lines = content.split('\n').filter((l) => l.trim().length > 0);

      const transformedSubredditLines: string[] = [];
      let subDocs = 0;
      let subWords = 0;
      let subTokens = 0;
      let subName = file.replace('.jsonl', '');

      for (const line of lines) {
        try {
          const thread: ExtractedRedditThread = JSON.parse(line);
          subName = thread.subreddit || subName;

          // 1. Build Natural Pre-Training Discourse Document
          const pretrainDoc = RedditDocumentBuilder.buildNaturalDiscourse(thread);
          const serializedPretrain = JSON.stringify(pretrainDoc);
          transformedSubredditLines.push(serializedPretrain);
          allTransformedDocs.push(serializedPretrain);

          subDocs++;
          subWords += pretrainDoc.metadata.wordCount;
          subTokens += pretrainDoc.metadata.estimatedTokens;
          totalChars += pretrainDoc.metadata.charCount;
          totalWords += pretrainDoc.metadata.wordCount;
          totalTokens += pretrainDoc.metadata.estimatedTokens;
          totalTransformed++;

          // 2. Build SFT Dialogue if comments or Q&A inquiry present
          if (thread.comments && thread.comments.length > 0) {
            const sftDoc = RedditDocumentBuilder.buildSftDialogue(thread);
            const serializedSft = JSON.stringify(sftDoc);
            transformedSubredditLines.push(serializedSft);
            allTransformedDocs.push(serializedSft);

            subDocs++;
            subWords += sftDoc.metadata.wordCount;
            subTokens += sftDoc.metadata.estimatedTokens;
            totalChars += sftDoc.metadata.charCount;
            totalWords += sftDoc.metadata.wordCount;
            totalTokens += sftDoc.metadata.estimatedTokens;
            totalTransformed++;
          }
        } catch {
          continue;
        }
      }

      const outFilePath = path.join(this.outputDir, file);
      if (transformedSubredditLines.length > 0) {
        await fs.writeFile(outFilePath, transformedSubredditLines.join('\n') + '\n', 'utf-8');
        log(`[REDDIT TRANSFORMER] ✅ Transformed ${transformedSubredditLines.length} documents into "${outFilePath}"`);
        subredditReports.push({
          subreddit: subName,
          docs: subDocs,
          words: subWords,
          tokens: subTokens,
        });
      }
    }

    // Write unified output/transformed/reddit.jsonl
    const unifiedPath = path.join('output/transformed', 'reddit.jsonl');
    if (allTransformedDocs.length > 0) {
      await fs.writeFile(unifiedPath, allTransformedDocs.join('\n') + '\n', 'utf-8');
      log(`[REDDIT TRANSFORMER] 🏛️ Wrote unified transformed dataset (${allTransformedDocs.length} docs) to "${unifiedPath}"`);
    }

    // Pretty-printed Token & Subreddit Report Table
    log('\n======================================================================');
    log('               📊 REDDIT DATASET TOKEN & VOLUME REPORT               ');
    log('======================================================================');
    log('Subreddit                | Documents | Total Words  | Est. Tokens    ');
    log('-------------------------+-----------+--------------+----------------');
    for (const r of subredditReports) {
      const sub = r.subreddit.padEnd(24);
      const docs = String(r.docs).padStart(9);
      const words = r.words.toLocaleString().padStart(12);
      const tokens = r.tokens.toLocaleString().padStart(14);
      log(`${sub} | ${docs} | ${words} | ${tokens}`);
    }
    log('======================================================================');
    log(`TOTAL DOCUMENTS        : ${totalTransformed.toLocaleString()}`);
    log(`TOTAL CHARACTERS (RAW) : ${totalChars.toLocaleString()} chars (${(totalChars / (1024 * 1024)).toFixed(2)} MB)`);
    log(`TOTAL WORDS            : ${totalWords.toLocaleString()} words`);
    log(`TOTAL ESTIMATED TOKENS : ~${totalTokens.toLocaleString()} tokens (~${(totalTokens / 1_000_000).toFixed(2)}M)`);
    log('======================================================================\n');

    return totalTransformed;
  }
}
