import { StackConfigLoader } from './config/stackConfigLoader.js';
import { StackOverflowConfig, StackOverflowConfigInput } from './config/stackConfig.js';
import { StackClient } from './client/stackClient.js';
import { IStackClient } from './client/stackClientInterface.js';
import { FsTagCache } from './cache/fsTagCache.js';
import { ITagCache } from './cache/cacheInterface.js';
import { StackStorage } from './storage/stackStorage.js';
import { RawTagDataset, StackQuestion } from './types/index.js';

export type StackProgressCallback = (message: string) => void;

/**
 * StackOverflowCollector Master Orchestrator:
 * Executes tag collection across input Stack Overflow tags.
 * Responsibilities:
 * - Paginate questions, accepted answers, all answers, comments, and metadata.
 * - Log API quota remaining and enforce rate limiting request delay.
 * - Persist tag pagination checkpoints for crash recovery.
 * - Save dataset output to output/stackoverflow/{tag}.json matching exact required log formatting.
 */
export class StackOverflowCollector {
  private readonly configLoader: StackConfigLoader;

  constructor(
    private readonly customClient?: IStackClient,
    private readonly customCache?: ITagCache,
    private readonly customStorage?: StackStorage
  ) {
    this.configLoader = new StackConfigLoader();
  }

  /**
   * Collects questions and answers for all tags specified in the configuration.
   *
   * @param input Tag string array or partial StackOverflowConfigInput
   * @param onProgress Logging callback
   * @returns Array of collected RawTagDataset objects
   */
  public async collect(
    input: StackOverflowConfigInput,
    onProgress?: StackProgressCallback
  ): Promise<RawTagDataset[]> {
    const config = this.configLoader.load(input);

    const log = (msg: string) => {
      if (onProgress) onProgress(msg);
      else console.log(msg);
    };

    log('Starting Stack Overflow Collector\n');

    const client: IStackClient = this.customClient || new StackClient(config);
    const cache: ITagCache = this.customCache || new FsTagCache(config);
    const storage: StackStorage = this.customStorage || new StackStorage(config);

    const datasets: RawTagDataset[] = [];

    for (const tag of config.tags) {
      log(`Collecting tag:\n${tag}\n`);

      let page = 1;
      let hasMore = true;
      const collectedQuestions: StackQuestion[] = [];

      if (config.fresh) {
        await cache.clearCheckpoint(tag);
      }

      // Check for existing tag checkpoint
      const checkpoint = !config.fresh && (await cache.getCheckpoint(tag));
      if (checkpoint) {
        page = checkpoint.currentPage;
        hasMore = checkpoint.hasMore;
        log(`[Resume Mode] Restoring checkpoint for tag "${tag}" at page ${page}...`);
      }

      try {
        while (hasMore && collectedQuestions.length < config.maxQuestions) {
          if (!config.stackExchangeKey && page > 25) {
            log(
              `  ℹ️ [Stack API Notice] Reached Page 25 unauthenticated limit (${collectedQuestions.length.toLocaleString()} questions). Set STACK_EXCHANGE_KEY env var to collect up to 10,000+ questions per tag.`
            );
            break;
          }

          const pageSize = Math.min(config.pageSize, config.maxQuestions - collectedQuestions.length);

          const response = await client.fetchQuestionsByTag(
            tag,
            page,
            pageSize,
            config.minScore,
            config.acceptedAnswersOnly
          );

          const pageQuestions: StackQuestion[] = [];
          for (const question of response.items) {
            if (collectedQuestions.length < config.maxQuestions) {
              pageQuestions.push(question);
              collectedQuestions.push(question);
            }
          }

          if (pageQuestions.length > 0) {
            await storage.appendQuestions(tag, pageQuestions);
          }

          log(
            `  [Tag: ${tag} | Page ${page} | Questions ${collectedQuestions.length}/${config.maxQuestions}] (Quota: ${response.quota_remaining}/${response.quota_max})`
          );

          hasMore = response.has_more;
          page++;

          // Save progress checkpoint
          await cache.saveCheckpoint({
            tag,
            currentPage: page,
            hasMore,
            collectedCount: collectedQuestions.length,
            updatedAt: new Date().toISOString(),
          });

          // Respect rate-limiting delay between page requests
          if (config.requestDelayMs > 0 && hasMore && collectedQuestions.length < config.maxQuestions) {
            await new Promise((res) => setTimeout(res, config.requestDelayMs));
          }
        }
      } catch (err: any) {
        log(`⚠️ Notice: Tag "${tag}" collection stopped (${err.message || String(err)}).`);
      }

      // Finalize tag dataset output file from streamed questions
      if (collectedQuestions.length > 0) {
        const savedPath = await storage.saveStreamedDataset(tag, collectedQuestions);
        await cache.clearCheckpoint(tag);

        const dataset: RawTagDataset = {
          tag,
          totalQuestions: collectedQuestions.length,
          collectedAt: new Date().toISOString(),
          questions: collectedQuestions,
        };

        datasets.push(dataset);

        log(`Collected:\n${collectedQuestions.length.toLocaleString()} questions\n`);
        log(`Saved:\n${savedPath}\n`);
      }
    }

    return datasets;
  }
}
