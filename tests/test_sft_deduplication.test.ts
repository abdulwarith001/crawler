import { describe, it, expect } from 'vitest';
import { SFTDeduplicator } from '../src/sft/sftDeduplicator.js';
import { SFTSample } from '../src/sft/types.js';

describe('SFT Deduplication Pipeline Tests', () => {
  const deduplicator = new SFTDeduplicator({
    enabled: true,
    exactDeduplication: true,
    normalizedDeduplication: true,
    semanticDeduplication: true,
    similarityThreshold: 0.80,
  });

  it('1. Exact duplicates: Two identical records -> one remains', () => {
    const samples: SFTSample[] = [
      {
        id: 'sft_so_1001',
        source: 'stackoverflow',
        messages: [
          { role: 'user', content: 'How do I sort a dictionary by key in Python?' },
          { role: 'assistant', content: 'Use sorted(d.items()) to sort a dictionary by key.' },
        ],
        metadata: { score: 100, isAccepted: true },
      },
      {
        id: 'sft_so_1002',
        source: 'stackoverflow',
        messages: [
          { role: 'user', content: 'How do I sort a dictionary by key in Python?' },
          { role: 'assistant', content: 'Use sorted(d.items()) to sort a dictionary by key.' },
        ],
        metadata: { score: 50, isAccepted: false },
      },
    ];

    const { uniqueSamples, report, reviewRecords } = deduplicator.deduplicate(samples);
    expect(uniqueSamples.length).toBe(1);
    expect(report.exactDuplicates).toBe(1);
    expect(uniqueSamples[0].id).toBe('sft_so_1001'); // Highest quality retained
    expect(reviewRecords[0].duplicateType).toBe('exact');
  });

  it('2. Normalized duplicates: Different whitespace/case/formatting -> one remains', () => {
    const samples: SFTSample[] = [
      {
        id: 'sft_so_2001',
        source: 'stackoverflow',
        messages: [
          { role: 'user', content: 'How do I append to a file in Python?' },
          { role: 'assistant', content: 'Use open("file.txt", "a") to append.' },
        ],
        metadata: { score: 80, isAccepted: true },
      },
      {
        id: 'sft_so_2002',
        source: 'stackoverflow',
        messages: [
          { role: 'user', content: 'how DO i   append TO  a file IN python??' },
          { role: 'assistant', content: 'USE open("file.txt", "a") TO APPEND.' },
        ],
        metadata: { score: 20, isAccepted: false },
      },
    ];

    const { uniqueSamples, report } = deduplicator.deduplicate(samples);
    expect(uniqueSamples.length).toBe(1);
    expect(report.normalizedDuplicates).toBe(1);
    expect(uniqueSamples[0].id).toBe('sft_so_2001');
  });

  it('3. Semantic duplicates: Different wording, same underlying question -> one remains', () => {
    const samples: SFTSample[] = [
      {
        id: 'sft_so_3001',
        source: 'stackoverflow',
        messages: [
          { role: 'user', content: 'How do I append text to an existing file in Python without overwriting?' },
          { role: 'assistant', content: 'Open the file in append mode using open(filename, "a")' },
        ],
        metadata: { score: 120, isAccepted: true },
      },
      {
        id: 'sft_so_3002',
        source: 'stackoverflow',
        messages: [
          { role: 'user', content: 'How can I add text to an existing file in Python without overwriting?' },
          { role: 'assistant', content: 'Use mode "a" when opening the file to append text without overwriting.' },
        ],
        metadata: { score: 40, isAccepted: false },
      },
    ];

    const { uniqueSamples, report } = deduplicator.deduplicate(samples);
    expect(uniqueSamples.length).toBe(1);
    expect(report.semanticDuplicates).toBe(1);
    expect(uniqueSamples[0].id).toBe('sft_so_3001');
  });

  it('4. Similar but distinct: Related topic but different problem -> BOTH remain', () => {
    const samples: SFTSample[] = [
      {
        id: 'sft_so_4001',
        source: 'stackoverflow',
        messages: [
          { role: 'user', content: 'How do I sort a Python dictionary by key?' },
          { role: 'assistant', content: 'Use sorted(d.items()) to sort by keys.' },
        ],
        metadata: { score: 50 },
      },
      {
        id: 'sft_so_4002',
        source: 'stackoverflow',
        messages: [
          { role: 'user', content: 'How do I merge two Python dictionaries into one?' },
          { role: 'assistant', content: 'Use d1.update(d2) or {**d1, **d2} to merge dictionaries.' },
        ],
        metadata: { score: 50 },
      },
    ];

    const { uniqueSamples, report } = deduplicator.deduplicate(samples);
    expect(uniqueSamples.length).toBe(2);
    expect(report.exactDuplicates).toBe(0);
    expect(report.normalizedDuplicates).toBe(0);
    expect(report.semanticDuplicates).toBe(0);
  });

  it('5. Cross-source duplicates: Stack Overflow + GitHub equivalent question -> one remains', () => {
    const samples: SFTSample[] = [
      {
        id: 'sft_so_5001',
        source: 'stackoverflow',
        messages: [
          { role: 'user', content: 'How do I sort a Python dictionary by value?' },
          { role: 'assistant', content: 'Use sorted(d.items(), key=lambda item: item[1])' },
        ],
        metadata: { score: 90, isAccepted: true },
      },
      {
        id: 'sft_gh_5002',
        source: 'github',
        messages: [
          { role: 'user', content: 'How do I sort a Python dictionary by value?' },
          { role: 'assistant', content: 'Use sorted(d.items(), key=lambda item: item[1])' },
        ],
        metadata: { score: 10, isAccepted: false },
      },
    ];

    const { uniqueSamples, report } = deduplicator.deduplicate(samples);
    expect(uniqueSamples.length).toBe(1);
    expect(report.crossSourceDuplicates).toBe(1);
  });

  it('6. Representative selection: Highest quality candidate selected deterministically', () => {
    const lowQuality: SFTSample = {
      id: 'sft_low',
      source: 'github',
      messages: [
        { role: 'user', content: 'Error in array map' },
        { role: 'assistant', content: 'Short answer' },
      ],
      metadata: { score: 1, isAccepted: false },
    };

    const highQuality: SFTSample = {
      id: 'sft_high',
      source: 'stackoverflow',
      messages: [
        { role: 'user', content: 'Error in array map' },
        { role: 'assistant', content: 'Detailed comprehensive explanation of array map behavior.' },
      ],
      metadata: { score: 150, isAccepted: true },
    };

    const selected = deduplicator.selectRepresentative(lowQuality, highQuality);
    expect(selected.id).toBe('sft_high');
  });

  it('7. No data corruption: Deduplication must not modify content of retained examples', () => {
    const originalText = 'How do I check if a file exists in Python?';
    const sample: SFTSample = {
      id: 'sft_so_7001',
      source: 'stackoverflow',
      messages: [
        { role: 'user', content: originalText },
        { role: 'assistant', content: 'Use os.path.exists(filepath) or Path(filepath).is_file()' },
      ],
    };

    const { uniqueSamples } = deduplicator.deduplicate([sample]);
    expect(uniqueSamples[0].messages[0].content).toBe(originalText);
  });
});
