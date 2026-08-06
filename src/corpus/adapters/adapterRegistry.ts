import { CorpusAdapter } from './adapterInterface.js';

export class NoMatchingAdapterError extends Error {
  constructor(message: string) {
    super(`[AdapterRegistry] ${message}`);
    this.name = 'NoMatchingAdapterError';
  }
}

/**
 * AdapterRegistry Subsystem:
 * Manages registered dataset plugin adapters and dynamically selects the matching adapter for any record.
 */
export class AdapterRegistry {
  private readonly adapters: CorpusAdapter[] = [];

  /**
   * Registers a new dataset plugin adapter.
   *
   * @param adapter CorpusAdapter instance
   */
  public registerAdapter(adapter: CorpusAdapter): void {
    if (!adapter || !adapter.plugin) return;
    this.adapters.push(adapter);
  }

  /**
   * Dynamically selects the first adapter that supports the given record.
   *
   * @param record Validated record object
   * @returns CorpusAdapter instance or null
   */
  public selectAdapter(record: unknown): CorpusAdapter | null {
    if (!record) return null;
    for (const adapter of this.adapters) {
      try {
        if (adapter.supports(record)) {
          return adapter;
        }
      } catch {
        // Continue checking other adapters
      }
    }
    return null;
  }

  /**
   * Retrieves an adapter by plugin name.
   *
   * @param pluginName Plugin source name (e.g. 'github', 'documentation', 'stackoverflow', 'wikipedia')
   * @returns CorpusAdapter instance or null
   */
  public getAdapterForPlugin(pluginName: string): CorpusAdapter | null {
    const normalized = (pluginName || '').toLowerCase().trim();
    return this.adapters.find((a) => a.plugin.toLowerCase().trim() === normalized) || null;
  }
}
