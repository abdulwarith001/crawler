/**
 * Evaluates whether a raw code block contains meaningful programming code or technical CLI commands,
 * filtering out empty strings, pure UI CSS declarations, and HTML navigation fragments.
 *
 * @param code Snippet or code block string
 * @returns boolean
 */
export function isMeaningfulCodeBlock(code: string): boolean {
  if (!code) return false;
  const trimmed = code.trim();
  if (trimmed.length === 0) return false;

  // Extremely short single tokens like "js" or "{" without context
  if (trimmed.length < 3 && !/^[0-9A-Za-z$_=+-]+$/.test(trimmed)) {
    return false;
  }

  // Pure HTML UI/navigation element dumps (e.g. "<div class='nav'><li>Home</li></div>")
  if (/^<(?:nav|div|ul|ol|li|header|footer|aside|span|button|a)\b[^>]*>[\s\S]*<\/(?:nav|div|ul|ol|li|header|footer|aside|span|button|a)>$/i.test(trimmed) &&
      !/(?:const|let|var|function|import|export|class|def|fn|val)\b/.test(trimmed)) {
    return false;
  }

  // Isolated UI JS event listener boilerplate without body logic (e.g. "document.querySelector('#btn').addEventListener('click', fn);")
  if (/^(?:document|window)\.(?:querySelector|getElementById|addEventListener)\s*\([^)]*\);?$/i.test(trimmed)) {
    return false;
  }

  return true;
}
