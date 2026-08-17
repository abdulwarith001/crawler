export interface ResolvedSourceMapping {
  tag: string;
  urls: string[];
}

export class TopicTagResolver {
  private static readonly KNOWN_TOPICS: Record<string, {
    gutendexTopic: string;
    gutenbergBookshelf?: string;
    libreTextsSubdomain?: string;
    openstaxSubject?: string;
  }> = {
    'computer-science': {
      gutendexTopic: 'computer science',
      gutenbergBookshelf: 'Computer_Science_(Bookshelf)',
      libreTextsSubdomain: 'eng.libretexts.org',
      openstaxSubject: 'Computer Science',
    },
    'programming': {
      gutendexTopic: 'computer science',
      gutenbergBookshelf: 'Computer_Science_(Bookshelf)',
      libreTextsSubdomain: 'eng.libretexts.org',
    },
    'mathematics': {
      gutendexTopic: 'mathematics',
      gutenbergBookshelf: 'Mathematics_(Bookshelf)',
      libreTextsSubdomain: 'math.libretexts.org',
      openstaxSubject: 'Math',
    },
    'math': {
      gutendexTopic: 'mathematics',
      gutenbergBookshelf: 'Mathematics_(Bookshelf)',
      libreTextsSubdomain: 'math.libretexts.org',
      openstaxSubject: 'Math',
    },
    'physics': {
      gutendexTopic: 'physics',
      gutenbergBookshelf: 'Physics_(Bookshelf)',
      libreTextsSubdomain: 'phys.libretexts.org',
      openstaxSubject: 'Science',
    },
    'philosophy': {
      gutendexTopic: 'philosophy',
      gutenbergBookshelf: 'Philosophy_(Bookshelf)',
      libreTextsSubdomain: 'human.libretexts.org',
      openstaxSubject: 'Humanities',
    },
    'history': {
      gutendexTopic: 'history',
      gutenbergBookshelf: 'History_(Bookshelf)',
      libreTextsSubdomain: 'human.libretexts.org',
      openstaxSubject: 'Social Sciences',
    },
    'economics': {
      gutendexTopic: 'economics',
      gutenbergBookshelf: 'Economics_(Bookshelf)',
      libreTextsSubdomain: 'biz.libretexts.org',
      openstaxSubject: 'Business',
    },
    'business': {
      gutendexTopic: 'business',
      gutenbergBookshelf: 'Economics_(Bookshelf)',
      libreTextsSubdomain: 'biz.libretexts.org',
      openstaxSubject: 'Business',
    },
    'chemistry': {
      gutendexTopic: 'chemistry',
      gutenbergBookshelf: 'Chemistry_(Bookshelf)',
      libreTextsSubdomain: 'chem.libretexts.org',
      openstaxSubject: 'Science',
    },
    'biology': {
      gutendexTopic: 'biology',
      gutenbergBookshelf: 'Biology_(Bookshelf)',
      libreTextsSubdomain: 'bio.libretexts.org',
      openstaxSubject: 'Science',
    },
    'engineering': {
      gutendexTopic: 'technology',
      gutenbergBookshelf: 'Technology_(Bookshelf)',
      libreTextsSubdomain: 'eng.libretexts.org',
      openstaxSubject: 'Science',
    },
    'technology': {
      gutendexTopic: 'technology',
      gutenbergBookshelf: 'Technology_(Bookshelf)',
      libreTextsSubdomain: 'eng.libretexts.org',
    },
    'law': {
      gutendexTopic: 'law',
      gutenbergBookshelf: 'Law_(Bookshelf)',
      libreTextsSubdomain: 'socialsci.libretexts.org',
    },
    'literature': {
      gutendexTopic: 'literature',
      gutenbergBookshelf: 'Harvard_Classics_(Bookshelf)',
      libreTextsSubdomain: 'human.libretexts.org',
    },
    'classics': {
      gutendexTopic: 'classics',
      gutenbergBookshelf: 'Harvard_Classics_(Bookshelf)',
      libreTextsSubdomain: 'human.libretexts.org',
    },
    'medicine': {
      gutendexTopic: 'medicine',
      gutenbergBookshelf: 'Medicine_(Bookshelf)',
      libreTextsSubdomain: 'med.libretexts.org',
    },
    'psychology': {
      gutendexTopic: 'psychology',
      gutenbergBookshelf: 'Psychology_(Bookshelf)',
      libreTextsSubdomain: 'socialsci.libretexts.org',
      openstaxSubject: 'Social Sciences',
    },
    'statistics': {
      gutendexTopic: 'statistics',
      gutenbergBookshelf: 'Mathematics_(Bookshelf)',
      libreTextsSubdomain: 'stats.libretexts.org',
      openstaxSubject: 'Math',
    },
  };

  /**
   * Resolves an array of tags (e.g. ['math', 'physics', 'computer-science'])
   * into executable API queries and catalog endpoints.
   */
  public static resolveTagsToUrls(tags: string[], allowedProviders: string[] = ['all']): string[] {
    const urls = new Set<string>();
    const providers = allowedProviders.map((p) => p.toLowerCase());
    const isAll = providers.includes('all') || providers.length === 0;

    for (const rawTag of tags) {
      const normalizedTag = rawTag.trim().toLowerCase().replace(/\s+/g, '-');
      const info = this.KNOWN_TOPICS[normalizedTag] || { gutendexTopic: rawTag.trim() };

      // 1. Gutendex API endpoint (topic query returns high-precision category books)
      if (isAll || providers.includes('gutenberg') || providers.includes('gutendex')) {
        urls.add(`https://gutendex.com/books?topic=${encodeURIComponent(info.gutendexTopic)}&languages=en`);
      }

      // 2. OpenStax Direct Catalog
      if (isAll || providers.includes('openstax')) {
        urls.add('https://openstax.org/subjects');
      }

      // 3. LibreTexts Library
      if (isAll || providers.includes('libretexts')) {
        if (info.libreTextsSubdomain) {
          urls.add(`https://${info.libreTextsSubdomain}/Bookshelves`);
        } else {
          urls.add('https://commons.libretexts.org');
        }
      }

      // 4. Standard Ebooks Feed
      if (isAll || providers.includes('standardebooks')) {
        urls.add('https://standardebooks.org/opds/all');
      }

      // 5. Gutenberg Bookshelf HTML
      if (isAll || providers.includes('gutenberg')) {
        if (info.gutenbergBookshelf) {
          urls.add(`https://www.gutenberg.org/wiki/${info.gutenbergBookshelf}`);
        }
      }
    }

    return Array.from(urls);
  }
}
