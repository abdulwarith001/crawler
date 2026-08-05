import { SearchResult, SearchStats } from '../types/search.js';

export interface SearchResultFormatter {
  readonly name: string;
  format(results: SearchResult[], stats?: SearchStats): string;
}
