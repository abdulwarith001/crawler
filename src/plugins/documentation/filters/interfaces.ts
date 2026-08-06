export interface UrlFilterResult {
  allowed: boolean;
  reason?: string;
}

export interface UrlFilter {
  readonly name: string;
  shouldKeep(url: string, seedUrl: string): UrlFilterResult;
}
