import { ExtractedFile, RepoMetadata } from '../types/index.js';

/**
 * RepoClassifier Subsystem:
 * Analyzes extracted repository files to synthesize primary language, license, package manager,
 * build tool, test framework, framework, and project classification type.
 */
export class RepoClassifier {
  /**
   * Analyzes extracted repository files to synthesize repository metadata and architectural attributes.
   *
   * @param owner Repository owner
   * @param repo Repository name
   * @param files List of classified ExtractedFile objects
   * @returns Synthesized RepoMetadata object
   */
  public classify(owner: string, repo: string, files: ExtractedFile[]): RepoMetadata {
    const fullName = `${owner}/${repo}`;
    const repoUrl = `https://github.com/${owner}/${repo}`;

    // 1. Language breakdown & primary language
    const languageSizes: Record<string, number> = {};
    const uniqueLanguages = new Set<string>();

    for (const file of files) {
      if (file.language && file.language !== 'Unknown') {
        uniqueLanguages.add(file.language);
        if (file.type === 'source') {
          languageSizes[file.language] = (languageSizes[file.language] || 0) + file.size;
        }
      }
    }

    let primaryLanguage = 'Unknown';
    let maxByteSize = -1;
    for (const [lang, bytes] of Object.entries(languageSizes)) {
      if (bytes > maxByteSize) {
        maxByteSize = bytes;
        primaryLanguage = lang;
      }
    }

    if (primaryLanguage === 'Unknown' && uniqueLanguages.size > 0) {
      primaryLanguage = Array.from(uniqueLanguages)[0];
    }

    // 2. License Detection
    const licenseFile = files.find((f) => f.path.toLowerCase().includes('license'));
    let license: string | undefined;
    if (licenseFile) {
      const contentUpper = licenseFile.content.toUpperCase();
      if (contentUpper.includes('MIT LICENSE') || contentUpper.includes('PERMISSION IS HEREBY GRANTED')) {
        license = 'MIT';
      } else if (contentUpper.includes('APACHE LICENSE')) {
        license = 'Apache-2.0';
      } else if (contentUpper.includes('GNU GENERAL PUBLIC LICENSE')) {
        license = 'GPL-3.0';
      } else if (contentUpper.includes('BSD 3-CLAUSE')) {
        license = 'BSD-3-Clause';
      } else if (contentUpper.includes('BSD 2-CLAUSE')) {
        license = 'BSD-2-Clause';
      } else {
        license = 'Custom / Unknown';
      }
    }

    // 3. Package Manager Detection
    let packageManager: string | undefined;
    if (files.some((f) => f.path.endsWith('pnpm-lock.yaml'))) packageManager = 'pnpm';
    else if (files.some((f) => f.path.endsWith('yarn.lock'))) packageManager = 'yarn';
    else if (files.some((f) => f.path.endsWith('package-lock.json') || f.path.endsWith('package.json'))) packageManager = 'npm';
    else if (files.some((f) => f.path.endsWith('Cargo.lock') || f.path.endsWith('Cargo.toml'))) packageManager = 'cargo';
    else if (files.some((f) => f.path.endsWith('poetry.lock') || f.path.endsWith('pyproject.toml'))) packageManager = 'poetry';
    else if (files.some((f) => f.path.endsWith('go.mod'))) packageManager = 'go modules';

    // 4. Build Tool Detection
    let buildTool: string | undefined;
    if (files.some((f) => f.path.includes('vite.config'))) buildTool = 'vite';
    else if (files.some((f) => f.path.includes('webpack.config'))) buildTool = 'webpack';
    else if (files.some((f) => f.path.includes('next.config'))) buildTool = 'next';
    else if (files.some((f) => f.path.includes('rollup.config'))) buildTool = 'rollup';
    else if (files.some((f) => f.path.includes('esbuild'))) buildTool = 'esbuild';
    else if (files.some((f) => f.path.toLowerCase().endsWith('makefile'))) buildTool = 'make';
    else if (files.some((f) => f.path.toLowerCase().endsWith('cmakelists.txt'))) buildTool = 'cmake';

    // 5. Test Framework Detection
    let testFramework: string | undefined;
    if (files.some((f) => f.path.includes('vitest.config'))) testFramework = 'vitest';
    else if (files.some((f) => f.path.includes('jest.config'))) testFramework = 'jest';
    else if (files.some((f) => f.path.includes('pytest.ini') || f.path.includes('conftest.py'))) testFramework = 'pytest';
    else if (files.some((f) => f.path.includes('playwright.config'))) testFramework = 'playwright';

    // 6. Framework Detection
    let framework: string | undefined;
    const pkgJsonFile = files.find((f) => f.path.endsWith('package.json'));
    if (pkgJsonFile) {
      const content = pkgJsonFile.content.toLowerCase();
      if (content.includes('"next"')) framework = 'Next.js';
      else if (content.includes('"react"')) framework = 'React';
      else if (content.includes('"vue"')) framework = 'Vue';
      else if (content.includes('"express"')) framework = 'Express';
      else if (content.includes('"@angular/core"')) framework = 'Angular';
      else if (content.includes('"svelte"')) framework = 'Svelte';
    }
    if (!framework && files.some((f) => f.path.endsWith('requirements.txt') || f.path.endsWith('pyproject.toml'))) {
      const reqFile = files.find((f) => f.path.endsWith('requirements.txt') || f.path.endsWith('pyproject.toml'));
      const content = reqFile?.content.toLowerCase() || '';
      if (content.includes('django')) framework = 'Django';
      else if (content.includes('fastapi')) framework = 'FastAPI';
      else if (content.includes('flask')) framework = 'Flask';
    }

    // 7. Project Type Detection
    let projectType = 'library';
    if (files.some((f) => f.path.includes('pnpm-workspace.yaml') || f.path.includes('lerna.json'))) {
      projectType = 'monorepo';
    } else if (framework || files.some((f) => f.path.startsWith('src/pages/') || f.path.startsWith('src/app/'))) {
      projectType = 'application';
    } else if (files.some((f) => f.path.startsWith('bin/') || f.path.startsWith('cli/'))) {
      projectType = 'tool';
    }

    return {
      name: fullName,
      owner,
      repo,
      url: repoUrl,
      primaryLanguage,
      languages: Array.from(uniqueLanguages).sort(),
      license,
      framework,
      packageManager,
      buildTool,
      testFramework,
      projectType,
    };
  }
}
