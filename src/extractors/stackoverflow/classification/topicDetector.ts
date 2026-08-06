import { Difficulty, QuestionType } from '../types/index.js';

export interface DetectionResult {
  detectedLanguage: string;
  detectedFramework?: string;
  questionType: QuestionType;
  difficulty: Difficulty;
  apiLibrary?: string;
}

/**
 * TopicDetector Subsystem:
 * Evaluates Stack Overflow tags, question title, and HTML text body to detect
 * programming language, framework, question type, difficulty rating, and API library.
 */
export class TopicDetector {
  private readonly tagLanguageMap: Record<string, string> = {
    typescript: 'TypeScript',
    javascript: 'JavaScript',
    js: 'JavaScript',
    ts: 'TypeScript',
    python: 'Python',
    py: 'Python',
    rust: 'Rust',
    rs: 'Rust',
    go: 'Go',
    golang: 'Go',
    java: 'Java',
    cpp: 'C++',
    'c++': 'C++',
    csharp: 'C#',
    'c#': 'C#',
    ruby: 'Ruby',
    php: 'PHP',
    html: 'HTML',
    css: 'CSS',
    sql: 'SQL',
    bash: 'Shell',
    shell: 'Shell',
  };

  private readonly frameworkMap: Record<string, string> = {
    reactjs: 'React',
    react: 'React',
    vuejs: 'Vue',
    vue: 'Vue',
    nextjs: 'Next.js',
    'next.js': 'Next.js',
    express: 'Express',
    expressjs: 'Express',
    django: 'Django',
    fastapi: 'FastAPI',
    flask: 'Flask',
    angular: 'Angular',
    svelte: 'Svelte',
    spring: 'Spring Boot',
    'spring-boot': 'Spring Boot',
  };

  /**
   * Analyzes tags, title, and body to detect language, framework, question type, difficulty, and API library.
   *
   * @param tags Tag array
   * @param title Question title
   * @param body Question HTML or plain text body
   * @returns DetectionResult object
   */
  public detect(tags: string[] = [], title: string = '', body: string = ''): DetectionResult {
    const cleanTags = tags.map((t) => t.toLowerCase());
    const combinedText = `${title} ${body}`.toLowerCase();

    // 1. Detect Language
    let detectedLanguage = 'Unknown';
    for (const tag of cleanTags) {
      if (Object.prototype.hasOwnProperty.call(this.tagLanguageMap, tag)) {
        detectedLanguage = this.tagLanguageMap[tag];
        break;
      }
    }
    if (detectedLanguage === 'Unknown') {
      if (combinedText.includes('typescript') || combinedText.includes('tsconfig')) detectedLanguage = 'TypeScript';
      else if (combinedText.includes('javascript') || combinedText.includes('console.log')) detectedLanguage = 'JavaScript';
      else if (combinedText.includes('python') || combinedText.includes('def ')) detectedLanguage = 'Python';
      else if (combinedText.includes('rust') || combinedText.includes('fn main')) detectedLanguage = 'Rust';
      else if (combinedText.includes('golang') || combinedText.includes('func main')) detectedLanguage = 'Go';
    }

    // 2. Detect Framework
    let detectedFramework: string | undefined;
    for (const tag of cleanTags) {
      if (Object.prototype.hasOwnProperty.call(this.frameworkMap, tag)) {
        detectedFramework = this.frameworkMap[tag];
        break;
      }
    }
    if (!detectedFramework) {
      if (combinedText.includes('next.js') || combinedText.includes('nextjs')) detectedFramework = 'Next.js';
      else if (combinedText.includes('react')) detectedFramework = 'React';
      else if (combinedText.includes('vue')) detectedFramework = 'Vue';
      else if (combinedText.includes('express')) detectedFramework = 'Express';
      else if (combinedText.includes('fastapi')) detectedFramework = 'FastAPI';
      else if (combinedText.includes('django')) detectedFramework = 'Django';
    }

    // 3. Question Type
    let questionType: QuestionType = 'how-to';
    const lowerTitle = title.toLowerCase();
    if (
      lowerTitle.includes('error') ||
      lowerTitle.includes('exception') ||
      lowerTitle.includes('failed to') ||
      lowerTitle.includes('uncaught')
    ) {
      questionType = 'error-resolution';
    } else if (
      lowerTitle.includes('why does') ||
      lowerTitle.includes("doesn't work") ||
      lowerTitle.includes('undefined') ||
      lowerTitle.includes('null')
    ) {
      questionType = 'debugging';
    } else if (
      lowerTitle.includes('difference between') ||
      lowerTitle.includes('what is') ||
      lowerTitle.includes('vs ') ||
      lowerTitle.includes('how does')
    ) {
      questionType = 'concept';
    }

    // 4. Difficulty
    let difficulty: Difficulty = 'intermediate';
    if (
      combinedText.includes('memory leak') ||
      combinedText.includes('concurrency') ||
      combinedText.includes('multithreading') ||
      combinedText.includes('ast') ||
      combinedText.includes('compiler') ||
      combinedText.includes('deadlock')
    ) {
      difficulty = 'advanced';
    } else if (
      combinedText.length < 300 ||
      lowerTitle.startsWith('how to') ||
      lowerTitle.includes('syntax') ||
      lowerTitle.includes('install')
    ) {
      difficulty = 'beginner';
    }

    // 5. API / Library
    let apiLibrary: string | undefined;
    const knownLibs = ['axios', 'pandas', 'numpy', 'cheerio', 'piscina', 'prisma', 'typeorm', 'vitest', 'jest', 'rxjs'];
    for (const lib of knownLibs) {
      if (cleanTags.includes(lib) || combinedText.includes(lib)) {
        apiLibrary = lib;
        break;
      }
    }

    return {
      detectedLanguage,
      detectedFramework,
      questionType,
      difficulty,
      apiLibrary,
    };
  }
}
