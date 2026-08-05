import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { OllamaEmbeddingProvider } from '../src/providers/ollamaEmbeddingProvider.js';

describe('OllamaEmbeddingProvider', () => {
  const originalFetch = global.fetch;

  beforeEach(() => {
    vi.restoreAllMocks();
  });

  afterEach(() => {
    global.fetch = originalFetch;
  });

  it('should send HTTP POST request to Ollama /api/embeddings and return float vector array', async () => {
    const mockVector = [0.012, -0.42, 0.91];

    global.fetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ embedding: mockVector }),
    } as Response);

    const provider = new OllamaEmbeddingProvider({
      model: 'nomic-embed-text',
      host: 'http://127.0.0.1:11434',
    });

    const embedding = await provider.embed('TypeScript Local Embeddings');

    expect(provider.model).toBe('nomic-embed-text');
    expect(embedding).toEqual(mockVector);
    expect(global.fetch).toHaveBeenCalledWith(
      'http://127.0.0.1:11434/api/embeddings',
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify({
          model: 'nomic-embed-text',
          prompt: 'TypeScript Local Embeddings',
        }),
      })
    );
  });

  it('should throw error for empty text input', async () => {
    const provider = new OllamaEmbeddingProvider();
    await expect(provider.embed('')).rejects.toThrow('Cannot generate embedding for empty text');
  });

  it('should throw descriptive error when Ollama returns HTTP failure status', async () => {
    global.fetch = vi.fn().mockResolvedValue({
      ok: false,
      status: 404,
      statusText: 'Not Found',
      text: async () => 'model "unknown-model" not found, try pulling it first',
    } as Response);

    const provider = new OllamaEmbeddingProvider({ model: 'unknown-model' });

    await expect(provider.embed('Test')).rejects.toThrow(
      'Ollama HTTP 404 Not Found: model "unknown-model" not found'
    );
  });

  it('should throw helpful message when local Ollama connection fails', async () => {
    global.fetch = vi.fn().mockRejectedValue(new TypeError('fetch failed'));

    const provider = new OllamaEmbeddingProvider();

    await expect(provider.embed('Test')).rejects.toThrow(
      "Could not connect to local Ollama instance at http://127.0.0.1:11434. Ensure Ollama is running ('ollama serve')"
    );
  });
});
