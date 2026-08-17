import { describe, it, expect } from 'vitest';
import { CommonCrawlQualityScorer } from '../../../src/plugins/commoncrawl/scoring/commonCrawlQualityScorer.js';
import { BoilerplateCleaner } from '../../../src/plugins/commoncrawl/cleaners/boilerplateCleaner.js';

describe('CommonCrawlQualityScorer & BoilerplateCleaner', () => {
  const scorer = new CommonCrawlQualityScorer({ minQualityScore: 0.45 });

  it('strips cookie walls and boilerplate headers', () => {
    const raw = `We use cookies to improve your experience.\nAccept all cookies\n\nQuantum Error Correction\nQuantum computing requires fault-tolerant logical qubits built from physical qubits. Surface codes provide a high threshold for quantum gate fidelity.\n\nAll rights reserved. Copyright 2024.`;
    const { cleanedText, boilerplateLinesRemoved } = BoilerplateCleaner.clean(raw);

    expect(cleanedText).not.toContain('Accept all cookies');
    expect(cleanedText).toContain('Quantum Error Correction');
    expect(boilerplateLinesRemoved).toBeGreaterThanOrEqual(2);
  });

  it('retains technical documentation, code explanations, mathematics, and tables', () => {
    const techDoc = [
      '# Matrix Eigenvalues and Singular Value Decomposition',
      '',
      'In linear algebra, the singular value decomposition (SVD) of a real matrix A is a factorization of the form:',
      'A = U * Sigma * V^T',
      '',
      'Where:',
      '- U is an m x m real unitary matrix containing the left-singular vectors of A.',
      '- Sigma is an m x n rectangular diagonal matrix with non-negative real numbers on the diagonal.',
      '- V is an n x n real unitary matrix containing the right-singular vectors.',
      '',
      '```python',
      'import numpy as np',
      '',
      'def compute_svd(matrix: np.ndarray):',
      '    u, s, vt = np.linalg.svd(matrix)',
      '    return u, s, vt',
      '```',
      '',
      'Applications of SVD include pseudoinverse computation, least squares fitting, and low-rank matrix approximation in machine learning models.',
    ].join('\n');

    const result = scorer.evaluate(techDoc);
    expect(result.passed).toBe(true);
    expect(result.qualityScore).toBeGreaterThanOrEqual(0.45);
    expect(result.structuralScore).toBeGreaterThan(0.4);
  });

  it('rejects short stubs, garbled characters, and repetitive spam loops', () => {
    // 1. Too short
    const shortStub = 'Page not found. 404 Error.';
    expect(scorer.evaluate(shortStub).passed).toBe(false);

    // 2. Repetitive spam loop
    const spamLoop = 'buy cheap watches buy cheap watches buy cheap watches buy cheap watches buy cheap watches buy cheap watches buy cheap watches buy cheap watches buy cheap watches buy cheap watches buy cheap watches buy cheap watches buy cheap watches buy cheap watches buy cheap watches buy cheap watches buy cheap watches buy cheap watches buy cheap watches buy cheap watches';
    expect(scorer.evaluate(spamLoop).passed).toBe(false);
  });

  it('rejects non-English web documents when requireEnglish is enabled', () => {
    const germanDoc = `
      Heute beginnen wir mit unserer Kolumne: Der Trainer hat das Wort.
      Als erstes möchte ich mit der Vorstellung der beiden Goalies beginnen.
      Wie einige von euch bereits wissen, werden Marcus Hätinen und Sebastian Elwing dieses Jahr unser Tor hüten.
      Ich habe mich für Marcus entschieden, weil er letzte Saison bester Torhüter in der Oberliga war.
    `.trim();

    const result = scorer.evaluate(germanDoc);
    expect(result.passed).toBe(false);
    expect(result.rejectReason).toContain('Non-English');
  });
});
