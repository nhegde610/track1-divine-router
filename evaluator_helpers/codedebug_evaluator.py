import re
import logging
from pygments.lexers import get_lexer_by_name, guess_lexer
from pygments.lexers.special import TextLexer
from pygments.lexers.python import PythonLexer, Python3Lexer
from tree_sitter_languages import get_parser

log = logging.getLogger("router.evaluator.codedebug")

_CODE_BLOCK = re.compile(r"```(\w*)\s*\n(.*?)```", re.S)

_PYTHON_INDICATORS = [
    re.compile(r"\bdef \w+\s*\("),
    re.compile(r"\bclass \w+"),
    re.compile(r"\bimport \b"),
    re.compile(r"\bfrom \b.*?\bimport \b"),
    re.compile(r"\belif \b"),
    re.compile(r"\bexcept\b"),
    re.compile(r"\blambda\b"),
    re.compile(r"\bprint\s*\("),
    re.compile(r"\bNone\b"),
    re.compile(r"\bTrue\b"),
    re.compile(r"\bFalse\b"),
    re.compile(r"__name__\s*==\s*['\"]__main__['\"]"),
    re.compile(r"self\.\w+"),
    re.compile(r"#.*?\n"),
]

def _is_python(code: str) -> bool:
    """Identify if the code block is Python using pattern fallback."""
    for pattern in _PYTHON_INDICATORS:
        if pattern.search(code):
            return True
    return False

_KNOWN_LANGUAGES = {
    "javascript", "js", "typescript", "ts", "tsx",
    "python", "py", "python3", "py3",
    "cpp", "c++", "c", "java", "rust", "rs", "go", "golang",
    "ruby", "rb", "php", "bash", "sh", "shell",
    "html", "css", "json", "yaml", "toml", "sql", "xml", "markdown"
}

_PYGMENTS_TO_TREE_SITTER = {
    "javascript": "javascript",
    "js": "javascript",
    "typescript": "typescript",
    "ts": "typescript",
    "tsx": "tsx",
    "python": "python",
    "py": "python",
    "cpp": "cpp",
    "c++": "cpp",
    "c": "c",
    "java": "java",
    "rust": "rust",
    "rs": "rust",
    "go": "go",
    "golang": "go",
    "ruby": "ruby",
    "rb": "ruby",
    "php": "php",
    "bash": "bash",
    "sh": "bash",
    "shell": "bash",
    "html": "html",
    "css": "css",
    "json": "json",
    "yaml": "yaml",
    "toml": "toml",
}

def evaluate(answer: str) -> bool:
    """
    Check for code blocks.
    - Use Pygments / pattern indicators to get the language of the code.
    - If the code is in Python, compile and verify it compiles without any issue.
      - If there is an issue, it failed.
      - If there is no issue, it passed.
    - In case it is some other language, use tree sitter to identify if it is valid.
    - If unable to determine which language it is (e.g. TextLexer, unrecognized language, or no lexer), return False.
    - If no code block is present, or if it is empty, fail.
    """
    blocks = _CODE_BLOCK.findall(answer)
    if not blocks:
        log.warning("Code evaluation failed: No fenced code block found.")
        return False
        
    lang, code = blocks[-1]
    lang = lang.strip().lower()
    code = code.strip()
    
    if not code:
        log.warning("Code evaluation failed: Fenced code block is empty.")
        return False

    # 1. Identify the language using Pygments / indicators
    lexer = None
    lang_determined = False
    
    if lang:
        try:
            lexer = get_lexer_by_name(lang)
            if lexer is not None and not isinstance(lexer, TextLexer):
                lang_determined = True
        except Exception:
            pass
            
    if not lang_determined:
        try:
            lexer = guess_lexer(code)
            if lexer is not None and not isinstance(lexer, TextLexer):
                lexer_aliases = [alias.lower() for alias in getattr(lexer, "aliases", [])]
                lexer_name = lexer.name.lower()
                has_known_alias = any(alias in _KNOWN_LANGUAGES for alias in lexer_aliases)
                has_known_name = lexer_name in _KNOWN_LANGUAGES
                if has_known_alias or has_known_name:
                    lang_determined = True
        except Exception:
            pass

    # Check if the resolved language is Python
    is_python = False
    if lang_determined and lexer is not None:
        if isinstance(lexer, (PythonLexer, Python3Lexer)):
            is_python = True
        else:
            for alias in getattr(lexer, "aliases", []):
                if alias.lower() in ("python", "py", "python3", "py3"):
                    is_python = True
                    break
            if not is_python and "python" in lexer.name.lower():
                is_python = True
    else:
        # Check python indicators as fallback for unlabeled Python blocks
        if _is_python(code):
            is_python = True
            lang_determined = True

    if is_python:
        # Verify it compiles without any issue
        try:
            compile(code, "<string>", "exec")
            log.info("Code evaluation passed: Python code block compiles successfully.")
            return True
        except Exception as e:
            log.warning("Code evaluation failed: Python compilation failed: %s", e)
            return False

    # If not Python, check if we can determine the language.
    # We must have a valid lexer that is not TextLexer, and has at least one alias in our known languages.
    if not lang_determined or lexer is None:
        log.warning("Code evaluation failed: Could not determine language for code block.")
        return False

    lexer_aliases = [alias.lower() for alias in getattr(lexer, "aliases", [])]
    lexer_name = lexer.name.lower()

    # 2. It is some other known language - use tree sitter to identify if it is valid
    # Map the lexer to a tree-sitter language name
    tree_sitter_lang = None
    for alias in lexer_aliases:
        if alias in _PYGMENTS_TO_TREE_SITTER:
            tree_sitter_lang = _PYGMENTS_TO_TREE_SITTER[alias]
            break
            
    if not tree_sitter_lang:
        if lexer_name in _PYGMENTS_TO_TREE_SITTER:
            tree_sitter_lang = _PYGMENTS_TO_TREE_SITTER[lexer_name]
        else:
            tree_sitter_lang = lexer_name.replace(" ", "").replace("+", "p")

    # Use tree-sitter to validate syntax
    try:
        parser = get_parser(tree_sitter_lang)
    except Exception as e:
        log.warning("Tree-sitter parser not found for language '%s': %s. Passing by default.", tree_sitter_lang, e)
        return True

    try:
        tree = parser.parse(bytes(code, "utf8"))
        if tree.root_node.has_error:
            log.warning("Code evaluation failed: Tree-sitter found syntax errors in %s code.", tree_sitter_lang)
            return False
        log.info("Code evaluation passed: Tree-sitter successfully parsed %s code.", tree_sitter_lang)
        return True
    except Exception as e:
        log.error("Error during tree-sitter parsing: %s", e)
        return False



