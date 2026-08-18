# Stage 2 Extraction Engine Guide

This guide explains how to run the Stage 2 Extraction Engines for normalizing collected raw datasets into clean, classified, structured JSON records.

---

## 1. 🐙 GitHub Extractor (`extract:github`)

Reads raw repository JSON datasets from `output/github/`, classifies every file into 1 of 10 structural categories, synthesizes repository metadata (primary language, package manager, build tool, test framework, framework, project type), and exports normalized records.

### Command Usage:
```bash
# Extract all raw repository datasets in output/github/:
npm run extract:github

# Custom input/output directories:
npm run extract:github -- output/github output/extracted/github
```

## 2. 📚 Documentation Extractor (`extract:doc`)

Reads raw documentation HTML/JSON pages from `output/documentation/`, parses DOM structures using Cheerio, classifies HTML blocks into 1 of 11 section types, extracts code blocks, tables, and hyperlinks, and exports normalized JSON records.

### Command Usage:
```bash
# Extract all raw documentation datasets in output/documentation/:
npm run extract:doc

# Custom input/output directories:
npm run extract:doc -- output/documentation output/extracted/documentation
```

### 11 Section Classification Types:
1. `heading`: Heading elements (`<h1>`–`<h6>`).
2. `paragraph`: Standard prose text paragraphs.
3. `api-reference`: Method signatures, parameters, endpoint specs.
4. `example`: Sample code & interactive demos.
5. `tutorial`: Step-by-step guides.
6. `warning`: Warning/danger callouts.
7. `tip`: Helpful tips & hints.
8. `callout`: General notes & admonitions.
9. `navigation`: Breadcrumbs & navbar elements.
10. `sidebar`: Table of contents & side navigation.
11. `footer`: Page footer navigation.

## 3. 💬 Stack Overflow Extractor (`extract:stack`)

Reads raw Stack Overflow Q&A datasets from `output/stackoverflow/`, parses question details, separates accepted answers vs community answers, extracts comments and code blocks, detects language/framework/difficulty/question type metadata, and exports normalized JSON records.

### Command Usage:
```bash
# Extract all raw Stack Overflow datasets in output/stackoverflow/:
npm run extract:stack

# Custom input/output directories:
npm run extract:stack -- output/stackoverflow output/extracted/stackoverflow
```

### Extracted Stack Overflow Structure:
* **`question`**: Title, body, score, views, tags, owner info, `detectedLanguage`, `detectedFramework`, `questionType` (`how-to`, `debugging`, `concept`, `error-resolution`), `difficulty` (`beginner`, `intermediate`, `advanced`).
* **`acceptedAnswer`**: Accepted answer payload (`isAccepted === true`).
* **`answers`**: Array of community answers.
* **`comments`**: Array of comments on questions and answers.
* **`codeBlocks`**: Code snippets (`isInline: false`) and inline code badges (`isInline: true`).
* **`metadata`**: `extractedAt`, `totalAnswers`, `totalComments`, `totalCodeBlocks`.

## 4. 🌐 Wikipedia Extractor (`extract:wiki`)

Reads raw Wikipedia HTML/JSON article datasets from `output/wikipedia/`, parses DOM structures using Cheerio, classifies HTML blocks into 1 of 10 semantic block types, extracts infobox key-value records, tables, citation references, and categories, and exports normalized JSON records.

### Command Usage:
```bash
# Extract all raw Wikipedia datasets in output/wikipedia/:
npm run extract:wiki

# Custom input/output directories:
npm run extract:wiki -- output/wikipedia output/extracted/wikipedia
```

### 10 Semantic Block Classification Types:
1. `summary`: Lead section prose paragraphs preceding the first heading.
2. `heading`: Section headers (`<h1>`–`<h6>`).
3. `paragraph`: Article body prose paragraphs (`<p>`).
4. `table`: Standard content data tables (`<table>`).
5. `infobox`: Article metadata sidebar (`table.infobox`).
6. `reference`: Footnote citations (`.reflist`, `ol.references`).
7. `category`: Article categories (`#mw-normal-catlinks`).
8. `image`: Figure boxes & thumbnails (`.thumb`, `<figure>`).
9. `navigation`: Navboxes (`.navbox`, `.vertical-navbox`).
10. `footer`: Page footer navigation (`#footer`).

* **Output Location**: Saved to `output/extracted/wikipedia/{slug}.json`.

---

## 5. 📚 Books Extractor (`extract:books`)

Parses raw PDF textbooks, EPUB digital editions, and UTF-8 plain-text masterworks into structured hierarchical chapters, sections, and metadata.

### Command Usage:
```bash
# Extract all downloaded books in output/raw/books/:
npm run extract:books

# Custom input/output paths:
npm run extract:books -- output/raw/books output/extracted/books
```

### Extraction Features:
* **Multi-Format Parsing**:
  - **PDF**: Extracts high-fidelity text pages, eliminates headers/footers, and reconstructs reading flow.
  - **EPUB**: Parses XML chapter manifests (`content.opf`, `toc.ncx`) and extracts XHTML sections in reading order.
  - **Plain Text / Gutenberg**: Strips Gutenberg legal headers & footers (`*** START OF THE PROJECT GUTENBERG... ***`) and segments chapters by regex patterns (`CHAPTER I`, `BOOK II`, etc.).
* **Multi-Volume Deduplication & Stitching**: Automatically discovers and combines multi-volume works (e.g. *Volume 1*, *Volume 2*) into unified document sequences.
* **Output Location**: Saved to `output/extracted/books/{slug}.json`.

---

## 6. 🤖 Reddit Extractor (`extract:reddit`)

Parses raw Reddit submissions and comment discussions, stripping bot boilerplate, user mentions, and evaluating every post against a **10-dimensional composite quality scorer**.

### Command Usage:
```bash
# Extract all raw Reddit submissions in output/raw/reddit/:
npm run extract:reddit

# Custom input and output directories:
npm run extract:reddit -- output/raw/reddit output/extracted/reddit
```

### Multi-Dimensional Quality Evaluation:
* **Substance & Information Density**: Evaluates body length, paragraph structure, and sentence coherence.
* **Discussion Depth**: Rewards threads with high comment counts and substantive community interactions.
* **Technical & Code Density**: Detects syntax blocks, math equations, and domain terminology.
* **Language Fluency**: Checks vocabulary diversity (Type-Token Ratio) and question formulation.
* **Spam & Bot Filtering**: Automatically rejects `AutoModerator` sticky messages, deleted placeholders (`[deleted]`, `[removed]`), and high link density ($> 35\%$).
* **Output Location**: Saved to `output/extracted/reddit/{subreddit}.jsonl`.

---

## 7. 🌐 Common Crawl Stream Extractor & Quality Filter

In Common Crawl, extraction and quality filtering occur **in-memory during the streaming pass** (`collect:cc`) to avoid writing hundreds of gigabytes of raw WET text to disk.

### Stream Processing Architecture:
* **WARC/1.0 Parser**: Streams records on the fly with chunked memory buffers without loading entire 400MB files into RAM.
* **Boilerplate Stripper**: Cleans cookie banners (*"Accept all cookies"*), copyright notices (*"All rights reserved"*), navigation menus, and newsletter popups.
* **Soft Quality Signals (Continuous Quality Scoring)**:
  - Technical docs, tables, mathematical formulations ($\LaTeX$), code snippets, and structured lists provide positive structural boosts rather than being rejected.
  - Natural stop-word distributions and vocabulary richness feed into `qualityScore >= 0.45`.
* **Hard Filters**: Rejects corrupted UTF-8 ($< 80\%$ readable), $< 250$ chars, $> 35\%$ link density, and $> 35\%$ repetition loops.
* **Document Hashing**: Calculates SHA-256 `textHash` on every retained document for exact deduplication.
* **Output Location**: Saved directly into rolling JSONL shards `output/raw/commoncrawl/cc_shard_00001.jsonl`, etc.

---

## 8. 📦 DevDocs Extractor (`extract:devdocs`)

Reads raw DevDocs JSON datasets from `output/raw/devdocs/`, parses clean HTML article partials using Cheerio AST parsing, extracts headings, converts fenced code blocks with language detection, transforms `<table>` structures into Markdown, and exports normalized records.

### Command Usage:
```bash
# Extract all raw DevDocs datasets in output/raw/devdocs/:
npm run extract:devdocs
```

### Parsing & Extraction Features:
* **AST HTML Cleaning**: Strips tracking tags, attribution footers, and noise elements (`<script>`, `<style>`, `<svg>`).
* **Code Block Syntax Detection**: Detects language tags (`class="language-tsx"`, `class="_code-py"`) and converts `<pre><code>` blocks into clean fenced code blocks.
* **Table Conversion**: Converts HTML `<table>` elements into standard Markdown tables.
* **Callout & Admonition Extraction**: Converts blockquotes, warnings, tips, and notes into structured text.
* **Token Estimation**: Computes per-article character and token estimates.
* **Output Location**: Saved to `output/extracted/devdocs/{slug}.json`.

---

## 9. 🧩 Competitive Programming Extractor (`extract:cp`)

Parses raw problem definitions, input/output specifications, mathematical constraints, sample test inputs, and solution editorials into structured records with estimated token counts and difficulty ratings.

### Command Usage:
```bash
# Extract all raw CP datasets in output/raw/cp/:
npm run extract:cp
```

### Parsing & Extraction Features:
* **Structured Specification Parsing**: Extracts problem description, input format, output format, and constraint bounds.
* **Sample Test Case Extraction**: Separates example inputs, expected outputs, and sample explanations.
* **Complexity & Reference Code Extraction**: Isolates algorithmic time/space complexity annotations ($O(N \log N)$) and C++/Python reference implementations.
* **Difficulty Classification**: Assigns `introductory`, `medium`, `hard`, or `advanced` based on algorithmic topic.
* **Output Location**: Saved to `output/extracted/cp/{source}.json`.

---

## 🧪 Testing

Run all unit test suites across all extractors:
```bash
npx vitest run tests/extractors/
```
