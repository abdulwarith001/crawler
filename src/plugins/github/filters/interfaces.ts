export interface FileFilterItem {
  path: string;
  sizeBytes?: number;
}

export interface FilterResult {
  allowed: boolean;
  reason?: string;
}

export interface FileFilter {
  readonly name: string;
  shouldKeep(item: FileFilterItem): FilterResult;
}
