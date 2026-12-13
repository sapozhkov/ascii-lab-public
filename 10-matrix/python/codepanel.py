"""Code panel under the scene: the source of scene.py scrolls like credits."""
import re


KEYWORDS = {
    "def", "return", "for", "in", "if", "elif", "else", "while", "import", "from",
    "class", "and", "or", "not", "is", "None", "True", "False", "lambda", "with", "as",
}
BUILTINS = {"range", "int", "len", "max", "min", "abs", "self", "math", "str", "float"}

COL_TEXT = 0xC9D1E3
COL_KEYWORD = 0xC792EA
COL_BUILTIN = 0x82AAFF
COL_NUMBER = 0xF78C6C
COL_STRING = 0xC3E88D
COL_COMMENT = 0x55607A
COL_LINENO = 0x3A4460
COL_LINENO_ACTIVE = 0xA0AACC
COL_TITLE = 0xA0AACC
COL_RUNNING = 0xFFCB6B

# one regex for the whole line; the same pattern works in JS
TOKEN_RE = re.compile(r"(#.*$)|(\"[^\"]*\"|'[^']*')|(\b\d+\.?\d*\b)|([A-Za-z_]\w*)|(\s+)|(.)")


def highlight(line):
    """Split a line into (text, color) chunks."""
    out = []
    prev_word = ""
    for m in TOKEN_RE.finditer(line):
        s = m.group(0)
        if m.group(1):
            color = COL_COMMENT
        elif m.group(2):
            color = COL_STRING
        elif m.group(3):
            color = COL_NUMBER
        elif m.group(4):
            if s in KEYWORDS:
                color = COL_KEYWORD
            elif s in BUILTINS or prev_word in ("def", "class"):
                color = COL_BUILTIN
            else:
                color = COL_TEXT
            prev_word = s
        else:
            color = COL_TEXT
        out.append((s, color))
    return out
