import { Readable, Transform } from 'node:stream';
import bz2 from 'unbzip2-stream';
import { RawWikiXmlPage } from '../types/index.js';

export type WikiPageCallback = (page: RawWikiXmlPage) => Promise<boolean | void>; // return false to stop stream

export class WikiXmlStreamParser {
  /**
   * Streams a Wikimedia XML dump (.xml or .xml.bz2), parsing <page> tags incrementally.
   *
   * @param inputStream Node.js readable stream (from Axios or fs.createReadStream)
   * @param isBz2 Whether the stream is bzip2-compressed
   * @param onPage Callback invoked for every extracted <page> block
   */
  public async parseStream(
    inputStream: Readable,
    isBz2 = true,
    onPage: WikiPageCallback
  ): Promise<{ totalParsedPages: number }> {
    let sourceStream: Readable = inputStream;

    if (isBz2) {
      sourceStream = inputStream.pipe(bz2());
    }

    let buffer = '';
    let totalParsedPages = 0;
    let shouldContinue = true;

    return new Promise((resolve, reject) => {
      sourceStream.on('data', async (chunk: Buffer | string) => {
        if (!shouldContinue) return;

        buffer += chunk.toString('utf-8');

        let pageStartIdx = buffer.indexOf('<page>');
        while (pageStartIdx !== -1) {
          const pageEndIdx = buffer.indexOf('</page>', pageStartIdx);
          if (pageEndIdx === -1) {
            // Incomplete <page> block in buffer, wait for more data
            break;
          }

          const pageXml = buffer.slice(pageStartIdx, pageEndIdx + 7);
          buffer = buffer.slice(pageEndIdx + 7);
          pageStartIdx = buffer.indexOf('<page>');

          totalParsedPages++;
          const parsedPage = this.extractPageData(pageXml);
          if (parsedPage) {
            sourceStream.pause();
            try {
              const res = await onPage(parsedPage);
              if (res === false) {
                shouldContinue = false;
                sourceStream.destroy();
                resolve({ totalParsedPages });
                return;
              }
            } catch (err) {
              sourceStream.destroy();
              reject(err);
              return;
            } finally {
              if (shouldContinue) {
                sourceStream.resume();
              }
            }
          }
        }

        // Prevent runaway memory buffer if no <page> is found for a long period
        if (buffer.length > 50_000_000 && pageStartIdx === -1) {
          buffer = buffer.slice(-10_000_000);
        }
      });

      sourceStream.on('end', () => {
        resolve({ totalParsedPages });
      });

      sourceStream.on('error', (err) => {
        reject(err);
      });
    });
  }

  private extractPageData(pageXml: string): RawWikiXmlPage | null {
    const titleMatch = pageXml.match(/<title>(.*?)<\/title>/s);
    if (!titleMatch) return null;
    const title = titleMatch[1].trim();

    const nsMatch = pageXml.match(/<ns>(\d+)<\/ns>/);
    const namespace = nsMatch ? parseInt(nsMatch[1], 10) : 0;

    const idMatch = pageXml.match(/<id>(\d+)<\/id>/);
    const id = idMatch ? idMatch[1] : `${Date.now()}`;

    const isRedirect = pageXml.includes('<redirect');

    const textMatch = pageXml.match(/<text\b[^>]*>(.*?)<\/text>/s);
    const wikitext = textMatch ? textMatch[1] : '';

    const timestampMatch = pageXml.match(/<timestamp>(.*?)<\/timestamp>/);
    const timestamp = timestampMatch ? timestampMatch[1] : undefined;

    return {
      id,
      title,
      namespace,
      isRedirect,
      wikitext,
      timestamp,
    };
  }
}
