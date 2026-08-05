import { EmbeddingProvider } from '../types/embedding.js';

export interface OllamaEmbeddingProviderConfig {
  model?: string;   // e.g. 'nomic-embed-text', 'bge-m3', 'all-minilm'
  host?: string;    // default: 'http://127.0.0.1:11434'
  timeout?: number; // default: 15000 ms
}

/**
 * OllamaEmbeddingProvider responsibility:
 * Generates vector embeddings locally by communicating with an Ollama service over HTTP.
 */
export class OllamaEmbeddingProvider implements EmbeddingProvider {
  readonly name = 'OllamaEmbeddingProvider';
  readonly model: string;
  readonly host: string;
  readonly timeout: number;

  constructor(config: OllamaEmbeddingProviderConfig = {}) {
    this.model = config.model ?? 'nomic-embed-text';
    this.host = (config.host ?? 'http://127.0.0.1:11434').replace(/\/+$/, '');
    this.timeout = config.timeout ?? 15000;
  }

  async embed(text: string): Promise<number[]> {
    if (!text || !text.trim()) {
      throw new Error('Cannot generate embedding for empty text string.');
    }

    const endpoint = `${this.host}/api/embeddings`;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), this.timeout);

    try {
      const response = await fetch(endpoint, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          model: this.model,
          prompt: text,
        }),
        signal: controller.signal,
      });

      clearTimeout(timer);

      if (!response.ok) {
        const errorText = await response.text().catch(() => '');
        throw new Error(
          `Ollama HTTP ${response.status} ${response.statusText}: ${errorText || 'Failed to generate embedding'}`
        );
      }

      const data = (await response.json()) as { embedding?: number[]; embeddings?: number[][] };

      if (Array.isArray(data.embedding)) {
        return data.embedding;
      }

      if (Array.isArray(data.embeddings) && data.embeddings.length > 0) {
        return data.embeddings[0];
      }

      throw new Error(`Invalid response structure from Ollama: ${JSON.stringify(data)}`);
    } catch (err: any) {
      clearTimeout(timer);

      if (err.name === 'AbortError') {
        throw new Error(`Ollama request timed out after ${this.timeout}ms (${this.host})`);
      }

      if (err.code === 'ECONNREFUSED' || err.message?.includes('fetch failed')) {
        throw new Error(
          `Could not connect to local Ollama instance at ${this.host}. Ensure Ollama is running ('ollama serve') and model '${this.model}' is installed ('ollama pull ${this.model}').`
        );
      }

      throw err;
    }
  }
}
