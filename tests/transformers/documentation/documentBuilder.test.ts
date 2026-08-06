import { describe, it, expect } from 'vitest';
import { Formatter } from '../../../src/transformers/documentation/formatting/formatter.js';
import { DocumentBuilder } from '../../../src/transformers/documentation/formatting/documentBuilder.js';

describe('DocumentBuilder & Formatter Subsystems', () => {
  it('should format documentation header and section blocks correctly', () => {
    const formatter = new Formatter();
    const header = formatter.formatHeader('Express Documentation', 'app.use()', 'https://expressjs.com/api.html#app.use');
    expect(header).toContain('Source: Express Documentation');
    expect(header).toContain('Title: app.use()');

    const exampleBlock = formatter.formatSection({
      type: 'example',
      language: 'js',
      code: 'app.use(express.json());',
    });
    expect(exampleBlock).toContain('Example:\n```js\napp.use(express.json());\n```');
  });

  it('should build complete TransformedDocDoc payload from raw extracted dataset', () => {
    const builder = new DocumentBuilder();
    const rawData = {
      title: 'app.use()',
      source: 'Express Documentation',
      url: 'https://expressjs.com/api.html#app.use',
      sections: [
        {
          type: 'heading',
          level: 2,
          text: 'app.use([path,] callback [, callback...])',
        },
        {
          type: 'paragraph',
          text: 'Mounts the specified middleware function or functions at the specified path.',
        },
        {
          type: 'example',
          code: 'app.use(express.json());',
        },
        {
          type: 'navigation',
          text: 'Docs > Express > API',
        },
      ],
    };

    const doc = builder.buildDocument(rawData);

    expect(doc.id).toBe('doc-app_use');
    expect(doc.source).toBe('documentation');
    expect(doc.title).toBe('app.use()');
    expect(doc.metadata.totalSectionsIncluded).toBe(3);
    expect(doc.text).toContain('Express Documentation');
    expect(doc.text).toContain('## app.use([path,] callback [, callback...])');
    expect(doc.text).not.toContain('Docs > Express > API');
  });
});
