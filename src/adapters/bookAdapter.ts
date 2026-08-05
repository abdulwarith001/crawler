import { Document, DocumentAdapter } from '../types/embedding.js';

/**
 * BookAdapter responsibility:
 * Converts cleaned book dataset records into normalized Document objects.
 */
export class BookAdapter implements DocumentAdapter<any> {
  toDocument(record: any): Document {
    const id = record.upc || record.slug || record.url || `book-${Math.random().toString(36).slice(2, 9)}`;
    const title = record.title || 'Untitled Book';
    const priceStr = record.price_formatted || (record.price ? `$${record.price}` : '');
    const ratingStr = record.rating || record.rating_num ? `Rating: ${record.rating || record.rating_num}/5` : '';
    const availabilityStr = record.availability || (record.in_stock ? 'In Stock' : '');

    const parts = [
      `Title: ${title}`,
      priceStr ? `Price: ${priceStr}` : null,
      ratingStr ? ratingStr : null,
      availabilityStr ? `Availability: ${availabilityStr}` : null,
    ].filter(Boolean);

    return {
      id,
      text: parts.join('\n'),
      metadata: {
        title: record.title || '',
        price: record.price ?? null,
        rating: record.rating ?? null,
        upc: record.upc || '',
        url: record.url || '',
      },
    };
  }
}
