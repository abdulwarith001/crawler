import { describe, it, expect } from 'vitest';
import { TopicDetector } from '../../../src/extractors/stackoverflow/classification/topicDetector.js';

describe('TopicDetector Subsystem', () => {
  const detector = new TopicDetector();

  it('should detect language and framework from tags and title correctly', () => {
    const result = detector.detect(
      ['typescript', 'reactjs', 'axios'],
      'How to fetch data with axios in React?',
      'Need an example'
    );

    expect(result.detectedLanguage).toBe('TypeScript');
    expect(result.detectedFramework).toBe('React');
    expect(result.apiLibrary).toBe('axios');
    expect(result.questionType).toBe('how-to');
    expect(result.difficulty).toBe('beginner');
  });

  it('should detect error-resolution question types and advanced difficulty', () => {
    const result = detector.detect(
      ['python', 'concurrency'],
      'TypeError: Uncaught Memory Leak Exception in Python multithreading',
      'Investigating deadlock and compiler memory leak issues.'
    );

    expect(result.detectedLanguage).toBe('Python');
    expect(result.questionType).toBe('error-resolution');
    expect(result.difficulty).toBe('advanced');
  });
});
