import { MetadataFilter, VectorItem } from '../types/search.js';

/**
 * SimpleMetadataFilter responsibility:
 * Filters vector search candidates based on key-value metadata criteria matching.
 */
export class SimpleMetadataFilter implements MetadataFilter {
  filter(item: VectorItem, criteria: Record<string, unknown> | undefined): boolean {
    if (!criteria || Object.keys(criteria).length === 0) {
      return true; // No filter specified, include all items
    }

    const itemMeta = item.metadata || {};

    for (const [key, expectedValue] of Object.entries(criteria)) {
      if (expectedValue === undefined || expectedValue === null) {
        continue;
      }

      const actualValue = itemMeta[key];

      // If item metadata key does not exist
      if (actualValue === undefined || actualValue === null) {
        return false;
      }

      // Case 1: Array matching (e.g. tags: ["react"])
      if (Array.isArray(actualValue)) {
        if (Array.isArray(expectedValue)) {
          const hasOverlap = expectedValue.some((v) => actualValue.includes(v));
          if (!hasOverlap) return false;
        } else {
          if (!actualValue.includes(expectedValue as string)) return false;
        }
        continue;
      }

      // Case 2: Exact primitive value comparison
      if (String(actualValue).toLowerCase() !== String(expectedValue).toLowerCase()) {
        return false;
      }
    }

    return true;
  }
}
