export interface TagCheckpoint {
  tag: string;
  currentPage: number;
  hasMore: boolean;
  collectedCount: number;
  updatedAt: string;
}

/**
 * Interface contract for Tag Checkpoint Cache Subsystem.
 */
export interface ITagCache {
  getCheckpoint(tag: string): Promise<TagCheckpoint | null>;
  saveCheckpoint(checkpoint: TagCheckpoint): Promise<void>;
  clearCheckpoint(tag: string): Promise<void>;
}
