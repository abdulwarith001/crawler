import pLimit from 'p-limit';
import { DevDocsConfigLoader } from './config/devdocsConfigLoader.js';
import { DevDocsConfig, DevDocsConfigInput } from './config/devdocsConfig.js';
import { DevDocsClient, IDevDocsClient } from './client/devdocsClient.js';
import { DevDocsStorage } from './storage/devdocsStorage.js';
import { RawDevDocsDataset, RawDevDocsPage, DevDocsManifestEntry } from './types/index.js';

export type DevDocsProgressCallback = (message: string) => void;

export class DevDocsCollector {
  private readonly configLoader: DevDocsConfigLoader;

  constructor(
    private readonly customClient?: IDevDocsClient,
    private readonly customStorage?: DevDocsStorage
  ) {
    this.configLoader = new DevDocsConfigLoader();
  }

  public async collect(
    input?: DevDocsConfigInput,
    onProgress?: DevDocsProgressCallback
  ): Promise<RawDevDocsDataset[]> {
    const config: DevDocsConfig = this.configLoader.load(input);
    const client = this.customClient || new DevDocsClient(config.requestTimeoutMs);
    const storage = this.customStorage || new DevDocsStorage(config);

    const log = (msg: string) => {
      if (onProgress) onProgress(msg);
      else console.log(msg);
    };

    log(`🚀 Starting DevDocs Documentation Collector...`);
    log(`Target slugs count: ${config.slugs.length}\n`);

    const manifest = await client.fetchManifest();
    const manifestMap = new Map<string, DevDocsManifestEntry>();
    for (const item of manifest) {
      manifestMap.set(item.slug, item);
      if (item.alias) {
        manifestMap.set(item.alias, item);
      }
    }

    const limit = pLimit(config.concurrency);
    const results: RawDevDocsDataset[] = [];
    let completed = 0;
    let skipped = 0;
    let failed = 0;
    let totalArticles = 0;
    const tasks = config.slugs.map((slug) =>
      limit(async () => {
        let targetSlug = slug;
        let meta = manifestMap.get(slug);

        if (!meta) {
          // Auto-resolve unversioned slug (e.g. "django" -> "django~5.1", "pandas" -> "pandas~2")
          const candidates = manifest.filter((m) => m.slug.startsWith(`${slug}~`));
          if (candidates.length > 0) {
            meta = candidates[0];
            targetSlug = meta.slug;
            log(`  ℹ️ Resolved unversioned slug "${slug}" -> "${targetSlug}"`);
          } else {
            meta = { name: slug, slug };
          }
        }

        const isFresh = await storage.isDatasetFresh(targetSlug, meta.mtime ?? undefined);
        if (isFresh) {
          log(`  ℹ️ [${targetSlug}] Already up-to-date in cache. Skipping...`);
          skipped++;
          const cached = await storage.loadRawDataset(targetSlug);
          if (cached) {
            results.push(cached);
            totalArticles += cached.totalArticles;
          }
          return;
        }

        log(`  📥 [${targetSlug}] Downloading documentation database...`);
        try {
          const [indexData, dbData] = await Promise.all([
            client.fetchIndex(targetSlug).catch(() => ({})),
            client.fetchDatabase(targetSlug),
          ]);

          const entryMetaMap = new Map<string, { name: string; type: string }>();
          const indexEntries = (indexData as any)?.entries;
          if (Array.isArray(indexEntries)) {
            for (const entry of indexEntries) {
              entryMetaMap.set(entry.path, { name: entry.name, type: entry.type });
            }
          }

          const rawPages: RawDevDocsPage[] = [];
          for (const [articlePath, htmlContent] of Object.entries(dbData)) {
            const entryMeta = entryMetaMap.get(articlePath);
            rawPages.push({
              path: articlePath,
              html: htmlContent,
              title: entryMeta?.name,
              type: entryMeta?.type,
            });
          }

          const dataset: RawDevDocsDataset = {
            slug: targetSlug,
            name: meta.name || targetSlug,
            type: meta.type ?? undefined,
            version: meta.version ?? undefined,
            release: meta.release ?? undefined,
            mtime: meta.mtime ?? undefined,
            attribution: meta.attribution ?? undefined,
            homeUrl: meta.links?.home ?? undefined,
            sourceCodeUrl: meta.links?.code ?? undefined,
            crawledAt: new Date().toISOString(),
            totalArticles: rawPages.length,
            entries: rawPages,
          };

          await storage.saveRawDataset(dataset);
          results.push(dataset);
          completed++;
          totalArticles += rawPages.length;
          log(`  ✅ [${targetSlug}] Saved ${rawPages.length.toLocaleString()} documentation articles.`);
        } catch (err: any) {
          failed++;
          log(`  ❌ [${targetSlug}] Failed to collect: ${err?.message || String(err)}`);
        }
      })
    );

    await Promise.all(tasks);

    log(`\n========================================`);
    log(`  DevDocs Collection Summary`);
    log(`========================================`);
    log(`  Total Targeted Slugs: ${config.slugs.length}`);
    log(`  Successfully Saved  : ${completed}`);
    log(`  Skipped (Cached)    : ${skipped}`);
    log(`  Failed              : ${failed}`);
    log(`  Total Articles      : ${totalArticles.toLocaleString()}`);
    log(`========================================\n`);

    return results;
  }
}
