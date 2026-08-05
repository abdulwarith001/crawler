import { describe, it, expect, vi, beforeEach } from 'vitest';
import axios from 'axios';
import { AxiosFetcher } from '../src/network/fetcher.js';

describe('AxiosFetcher', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it('should return page status 200, headers, and html content on success', async () => {
    const mockResponse = {
      status: 200,
      headers: { 'content-type': 'text/html; charset=utf-8', server: 'nginx' },
      data: '<html><head><title>Test</title></head><body>Hello</body></html>',
      request: { res: { responseUrl: 'https://example.com/' } },
    };

    vi.spyOn(axios.Axios.prototype, 'get').mockResolvedValueOnce(mockResponse);

    const fetcher = new AxiosFetcher();
    const result = await fetcher.fetch('https://example.com');

    expect(result.status).toBe(200);
    expect(result.url).toBe('https://example.com/');
    expect(result.html).toBe('<html><head><title>Test</title></head><body>Hello</body></html>');
    expect(result.headers['content-type']).toBe('text/html; charset=utf-8');
    expect(result.headers['server']).toBe('nginx');
    expect(result.error).toBeUndefined();
  });

  it('should not retry 404 client errors and return error status', async () => {
    const errorResponse = {
      response: {
        status: 404,
        headers: { 'content-type': 'text/html' },
      },
      isAxiosError: true,
      message: 'Request failed with status code 404',
    };

    const getSpy = vi.spyOn(axios.Axios.prototype, 'get').mockRejectedValueOnce(errorResponse);

    const fetcher = new AxiosFetcher({ maxRetries: 3 });
    const result = await fetcher.fetch('https://example.com/missing');

    expect(result.status).toBe(404);
    expect(result.html).toBeNull();
    expect(result.error).toContain('404');
    expect(getSpy).toHaveBeenCalledTimes(1); // 4xx shouldn't retry!
  });

  it('should retry 500 server errors using backoff and fail after maxRetries', async () => {
    const serverError = {
      response: { status: 500, headers: {} },
      isAxiosError: true,
      message: 'Internal Server Error',
    };

    const getSpy = vi.spyOn(axios.Axios.prototype, 'get').mockRejectedValue(serverError);

    const fetcher = new AxiosFetcher({ maxRetries: 2, retryDelayMs: 10 });
    const result = await fetcher.fetch('https://example.com/error');

    expect(result.status).toBe(500);
    expect(result.html).toBeNull();
    expect(getSpy).toHaveBeenCalledTimes(3); // 1 initial attempt + 2 retries
  });

  it('should recover if a retry succeeds', async () => {
    const serverError = {
      response: { status: 503, headers: {} },
      isAxiosError: true,
      message: 'Service Unavailable',
    };

    const successResponse = {
      status: 200,
      headers: { 'content-type': 'text/html' },
      data: '<html>Recovered</html>',
    };

    const getSpy = vi.spyOn(axios.Axios.prototype, 'get')
      .mockRejectedValueOnce(serverError)
      .mockResolvedValueOnce(successResponse);

    const fetcher = new AxiosFetcher({ maxRetries: 2, retryDelayMs: 10 });
    const result = await fetcher.fetch('https://example.com/retry-success');

    expect(result.status).toBe(200);
    expect(result.html).toBe('<html>Recovered</html>');
    expect(getSpy).toHaveBeenCalledTimes(2);
  });
});
