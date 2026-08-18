import { StackConfigLoader } from './config/stackConfigLoader.js';
import { StackOverflowConfig, StackOverflowConfigInput } from './config/stackConfig.js';
import { StackClient } from './client/stackClient.js';
import { IStackClient } from './client/stackClientInterface.js';
import { FsTagCache } from './cache/fsTagCache.js';
import { ITagCache } from './cache/cacheInterface.js';
import { StackStorage } from './storage/stackStorage.js';
import { RawTagDataset, StackQuestion } from './types/index.js';
import { QuestionFilter } from './filters/questionFilter.js';

export type StackProgressCallback = (message: string) => void;

/**
 * StackOverflowCollector Master Orchestrator:
 * Executes tag collection across input Stack Overflow tags.
 * Responsibilities:
 * - Paginate questions, accepted answers, all answers, comments, and metadata.
 * - Enforce strict minScore and acceptedAnswersOnly filters before persisting.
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
      const seenQuestionIds = new Set<number>();

      if (config.fresh) {
        await cache.clearCheckpoint(tag);
      }

      // 1. Check if tag was already harvested and complete
      const existingDataset = !config.fresh ? await storage.loadDataset(tag) : null;
      if (existingDataset && existingDataset.totalQuestions >= config.maxQuestions) {
        log(`  ⏭️ Tag "${tag}" already complete with ${existingDataset.totalQuestions.toLocaleString()} questions (target: ${config.maxQuestions}) - skipping.\n`);
        datasets.push(existingDataset);
        continue;
      }

      // 2. If tag is incomplete, load existing questions and resume from next page
      if (existingDataset && existingDataset.questions.length > 0) {
        for (const q of existingDataset.questions) {
          collectedQuestions.push(q);
          seenQuestionIds.add(q.question_id);
        }
        page = Math.floor(existingDataset.questions.length / config.pageSize) + 1;
        log(
          `  🔄 [Complement Mode] Tag "${tag}" has ${existingDataset.totalQuestions} existing questions. Resuming from Page ${page} to harvest remaining ${config.maxQuestions - existingDataset.totalQuestions} questions...`
        );
      }

      const checkpoint = !config.fresh && (await cache.getCheckpoint(tag));
      if (checkpoint) {
        page = Math.max(page, checkpoint.currentPage);
        hasMore = checkpoint.hasMore;
        if (!hasMore && collectedQuestions.length < config.maxQuestions) {
          hasMore = true;
        }
        log(`[Resume Mode] Restoring checkpoint for tag "${tag}" at page ${page}...`);
      }

      let consecutiveEmptyPages = 0;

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
            if (
              !seenQuestionIds.has(question.question_id) &&
              QuestionFilter.isValid(question, {
                minScore: config.minScore,
                acceptedAnswersOnly: config.acceptedAnswersOnly,
              })
            ) {
              if (collectedQuestions.length < config.maxQuestions) {
                seenQuestionIds.add(question.question_id);
                pageQuestions.push(question);
                collectedQuestions.push(question);
              }
            }
          }

          page++;
          // As long as items are returned, continue paginating until maxQuestions is reached or items are exhausted
          hasMore = response.items.length > 0;

          if (pageQuestions.length > 0) {
            consecutiveEmptyPages = 0;
            log(
              `  [${tag}] Page ${page - 1}: Collected ${pageQuestions.length} valid questions (Total: ${collectedQuestions.length}/${config.maxQuestions}, Quota: ${response.quota_remaining}/${response.quota_max})`
            );
          } else {
            consecutiveEmptyPages++;
            log(
              `  [${tag}] Page ${page - 1}: 0 valid questions passed filter (Quota: ${response.quota_remaining}/${response.quota_max})`
            );
            if (consecutiveEmptyPages >= 3) {
              log(
                `  ℹ️ [Tag Complete] 3 consecutive pages yielded 0 new valid questions for "${tag}". Tag collection complete.`
              );
              break;
            }
          }

          await cache.saveCheckpoint({
            tag,
            currentPage: page,
            hasMore,
            collectedCount: collectedQuestions.length,
            updatedAt: new Date().toISOString(),
          });

          if (config.requestDelayMs > 0 && hasMore && collectedQuestions.length < config.maxQuestions) {
            await new Promise((res) => setTimeout(res, config.requestDelayMs));
          }
        }

        const now = new Date().toISOString();
        const rawDataset: RawTagDataset = {
          tag,
          collectedAt: now,
          fetchedAt: now,
          totalQuestions: collectedQuestions.length,
          questions: collectedQuestions,
        };

        const targetFile = await storage.saveDataset(rawDataset);
        datasets.push(rawDataset);

        log(`Collected:\n${collectedQuestions.length} questions\n`);
        log(`Saved:\n${targetFile}\n`);
      } catch (err: any) {
        log(`❌ Error collecting tag "${tag}": ${err.message}`);
      }
    }

    log(`========================================`);
    log(`  Stack Overflow Collection Summary`);
    log(`========================================`);
    log(`  Tags Processed : ${config.tags.length}`);
    log(`  Total Questions: ${datasets.reduce((acc, d) => acc + d.totalQuestions, 0)}`);
    log(`========================================\n`);

    return datasets;
  }
}
