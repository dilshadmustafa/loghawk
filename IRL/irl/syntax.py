"""IRL 0.1: lexer, AST and structural parser. No eval/exec."""
from __future__ import annotations
from dataclasses import dataclass, field
import re, json

class IRLError(Exception):
    pass

class ParseError(IRLError):
    pass

@dataclass(frozen=True)
class Token:
    value: str
    line: int
    kind: str

@dataclass(frozen=True)
class Node:
    words: tuple[str, ...]
    line: int
    body: tuple["Node", ...] | None = None

    @property
    def text(self):
        return " ".join(self.words)

LEX = re.compile(r'(?P<COMMENT>\#[^\n]*|//[^\n]*)|(?P<NL>\n|;)|(?P<SPACE>[^\S\n]+)|(?P<STRING>"(?:\\.|[^"\\\n])*")|(?P<WORD>[A-Za-z_][A-Za-z0-9_.-]*|[0-9]+(?:\.[0-9]+)?)|(?P<PUNCT>[{}(),:=])')

def tokenize(source: str) -> list[Token]:
    pos, line = 0, 1
    tokens = []
    while pos < len(source):
        m = LEX.match(source, pos)
        if not m:
            raise ParseError(f"line {line}: unexpected character {source[pos]!r}")
        kind, value = m.lastgroup, m.group()
        if kind == "STRING":
            unquote(value)
        if kind not in ("COMMENT", "SPACE"):
            tokens.append(Token(value, line, kind))
        line += value.count("\n")
        pos = m.end()
    tokens.append(Token("", line, "EOF"))
    return tokens

def unquote(value: str) -> str:
    if value.startswith('"'):
        try:
            return json.loads(value)
        except ValueError as e:
            raise ParseError(f"invalid string {value}") from e
    return value

class Parser:
    def __init__(self, source):
        self.tokens = tokenize(source)
        self.i = 0

    def peek(self):
        return self.tokens[self.i]

    def pop(self):
        t = self.peek()
        self.i += 1
        return t

    def parse(self):
        nodes = self.block(False)
        if not nodes:
            raise ParseError("empty IRL program")
        if nodes[0].words[0] == "investigation":
            if len(nodes) != 1 or len(nodes[0].words) != 2 or nodes[0].body is None:
                raise ParseError("expected exactly one investigation NAME { ... }")
            return nodes[0]
        return Node(("investigation", "Interactive"), 1, tuple(nodes))

    def block(self, nested):
        nodes = []
        while True:
            tok = self.peek()
            if tok.kind == "NL":
                self.pop()
                continue
            if tok.kind == "EOF":
                if nested:
                    raise ParseError(f"line {tok.line}: unclosed block")
                return nodes
            if tok.value == "}":
                if not nested:
                    raise ParseError(f"line {tok.line}: unexpected closing brace")
                self.pop()
                return nodes
            line = tok.line
            words, depth = [], 0
            while True:
                t = self.peek()
                if t.kind == "EOF" or (depth == 0 and (t.kind == "NL" or t.value in ("{", "}"))):
                    break
                t = self.pop()
                if t.kind == "NL":
                    continue
                if t.value == "(":
                    depth += 1
                elif t.value == ")":
                    depth -= 1
                    if depth < 0:
                        raise ParseError(f"line {t.line}: unexpected ')'")
                if t.value in ("{", "}"):
                    raise ParseError(f"line {t.line}: unexpected brace inside arguments")
                words.append(t.value)
            if depth:
                raise ParseError(f"line {line}: unclosed argument list")
            if not words:
                raise ParseError(f"line {line}: expected statement")
            # Continuation clauses in the original IRL sketches.
            while self.peek().kind == "NL":
                j = self.i
                while self.tokens[j].kind == "NL":
                    j += 1
                nxt = self.tokens[j].value
                continuation = ("correlate" in words and nxt in ("with", "by")) or (
                    words[:2] == ["investigate", "until"] and nxt == "limit")
                if not continuation:
                    break
                self.i = j
                while self.peek().kind not in ("NL", "EOF") and self.peek().value not in ("{", "}"):
                    words.append(self.pop().value)
            body = None
            if self.peek().value == "{":
                self.pop()
                body = tuple(self.block(True))
            nodes.append(Node(tuple(words), line, body))

def parse(source: str) -> Node:
    return Parser(source).parse()

def flatten(node: Node):
    """List-style bodies (evidence names, keys, conclusion fields)."""
    if node.body is None:
        return []
    result = []
    for item in node.body:
        if item.body is not None:
            raise ParseError(f"line {item.line}: expected list item")
        result.extend(unquote(x) for x in item.words if x != ",")
    return result

def csv_words(words):
    return [unquote(x) for x in words if x != ","]

def arguments(words, line):
    if not words:
        raise ParseError(f"line {line}: missing collector name")
    name = unquote(words[0])
    rest = list(words[1:])
    if not rest:
        return name, {}
    if rest[0] != "(" or rest[-1] != ")":
        raise ParseError(f"line {line}: expected collector(arg = value, ...)")
    rest = rest[1:-1]
    kwargs = {}
    while rest:
        if len(rest) < 3 or rest[1] != "=":
            raise ParseError(f"line {line}: expected named argument")
        k, _, raw = rest[:3]
        if k in kwargs:
            raise ParseError(f"line {line}: duplicate argument {k}")
        if raw.startswith('"'):
            value = unquote(raw)
        elif raw in ("true", "false"):
            value = raw == "true"
        elif raw == "null":
            value = None
        elif re.fullmatch(r'\d+(\.\d+)?', raw):
            value = float(raw) if "." in raw else int(raw)
        else:
            raise ParseError(f"line {line}: argument values must be literals")
        kwargs[k] = value
        rest = rest[3:]
        if rest:
            if rest.pop(0) != "," or not rest:
                raise ParseError(f"line {line}: expected comma and another argument")
    return name, kwargs
