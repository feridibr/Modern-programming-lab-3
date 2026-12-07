# MPLT Lab 3 - 01 INTERPRETER: evaluate() and run()
# Completed Python version.
#
# The parser and type checker are supplied by the lab. The student implementation
# below completes the dynamic semantics (evaluation) and the run() pipeline.
#
# Run with:
#     python3 01_minilang_interpreter.py
#
# Expected final line:
#     DONE
#
# Python 3.10 or newer is required because this file uses structural pattern matching.

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Callable, Literal, NoReturn

# =====================================================================================
# STUDENT ZONE
# =====================================================================================

# ---------- Grammar (EBNF). Lab 2, plus let ----------
#   expr    = "let" IDENT "=" expr "in" expr
#           | "if" expr "then" expr "else" expr
#           | compare ;
#   compare = sum [ ">" sum ] ;
#   sum     = term { ("+" | "-") term } ;
#   term    = primary { "*" primary } ;
#   primary = INT | STRING | IDENT | "(" expr ")" ;
#
# Pipeline: source text --tokenize--> list[Token] --parse--> Expr --check--> Type
#                                                              \--evaluate--> Value


# ---------- AST: one class per kind. Together they form the Expr algebraic data type ----------
@dataclass(frozen=True)
class Int:
    value: int


@dataclass(frozen=True)
class Str:
    value: str


@dataclass(frozen=True)
class Var:
    name: str


@dataclass(frozen=True)
class Add:
    left: Expr
    right: Expr


@dataclass(frozen=True)
class Sub:
    left: Expr
    right: Expr


@dataclass(frozen=True)
class Mul:
    left: Expr
    right: Expr


@dataclass(frozen=True)
class Gt:
    left: Expr
    right: Expr


@dataclass(frozen=True)
class If:
    cond: Expr
    then: Expr
    else_: Expr


@dataclass(frozen=True)
class Let:
    name: str
    value: Expr
    body: Expr


Expr = Int | Str | Var | Add | Sub | Mul | Gt | If | Let


# ---------- Lexer (Lab 2, plus "=" and the keywords let, in) ----------
@dataclass(frozen=True)
class Token:
    kind: str
    text: str
    pos: int


class ParseError(Exception):
    """Raised when the source text does not follow the MiniLang grammar."""


RULES: list[tuple[str, re.Pattern[str]]] = [
    ("ws", re.compile(r"\s+")),
    ("int", re.compile(r"[0-9]+")),
    ("ident", re.compile(r"[A-Za-z_]\w*")),
    ("str", re.compile(r'"[^"]*"')),
    ("+", re.compile(r"\+")),
    ("-", re.compile(r"-")),
    ("*", re.compile(r"\*")),
    (">", re.compile(r">")),
    ("=", re.compile(r"=")),
    ("(", re.compile(r"\(")),
    (")", re.compile(r"\)")),
]
KW = {"if", "then", "else", "let", "in"}


def tokenize(src: str) -> list[Token]:
    """Convert source text into tokens, preserving each token's source position."""
    out: list[Token] = []
    pos = 0
    while pos < len(src):
        t = match_at(src, pos)
        if t.kind != "ws":
            out.append(t)
        pos += len(t.text)
    out.append(Token("eof", "", pos))
    return out


def match_at(src: str, pos: int) -> Token:
    """Match the next token at exactly pos; otherwise report a lexical error."""
    for kind, rx in RULES:
        m = rx.match(src, pos)
        if m is None:
            continue
        text = m.group(0)
        k = text if kind == "ident" and text in KW else kind
        return Token(k, text, pos)
    raise ParseError(f"bad character '{src[pos]}' at {pos}")


# ---------- Parser (Lab 2 solution, plus let) ----------
class Parser:
    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.i = 0

    def peek(self) -> Token:
        return self.tokens[self.i]

    def next(self) -> Token:
        t = self.tokens[self.i]
        self.i += 1
        return t

    def expect(self, kind: str) -> Token:
        t = self.next()
        if t.kind != kind:
            raise ParseError(f"expected {kind} at {t.pos}")
        return t


def parse(src: str) -> Expr:
    """Parse a complete source program into an expression tree."""
    p = Parser(tokenize(src))
    e = parse_expr(p)
    p.expect("eof")
    return e


def parse_expr(p: Parser) -> Expr:
    # let initializer and body are expressions; the initializer is parsed before "in".
    if p.peek().kind == "let":
        p.next()
        name = p.expect("ident").text
        p.expect("=")
        value = parse_expr(p)
        p.expect("in")
        return Let(name, value, parse_expr(p))

    if p.peek().kind != "if":
        return parse_compare(p)

    p.next()
    cond = parse_expr(p)
    p.expect("then")
    then = parse_expr(p)
    p.expect("else")
    return If(cond, then, parse_expr(p))


def parse_compare(p: Parser) -> Expr:
    left = parse_sum(p)
    if p.peek().kind != ">":
        return left
    p.next()
    return Gt(left, parse_sum(p))


def parse_sum(p: Parser) -> Expr:
    left = parse_term(p)
    while p.peek().kind in ("+", "-"):
        op = p.next().kind
        right = parse_term(p)
        left = Add(left, right) if op == "+" else Sub(left, right)
    return left


def parse_term(p: Parser) -> Expr:
    left = parse_primary(p)
    while p.peek().kind == "*":
        p.next()
        left = Mul(left, parse_primary(p))
    return left


def parse_primary(p: Parser) -> Expr:
    t = p.next()
    match t.kind:
        case "int":
            return Int(int(t.text))
        case "str":
            return Str(t.text[1:-1])
        case "ident":
            return Var(t.text)
        case "(":
            e = parse_expr(p)
            p.expect(")")
            return e
        case _:
            raise ParseError(f"unexpected {t.kind} at {t.pos}")


# ---------- Static semantics: Γ ⊢ e : T ----------
Type = Literal["int", "string", "bool"]
Env = dict[str, Type]


class CheckError(Exception):
    """Raised when an expression is not well-typed."""


def assert_never(x: NoReturn) -> NoReturn:
    raise AssertionError(f"no case for: {x!r}")


def check(e: Expr, env: Env) -> Type:
    """Type-check an expression using the static environment Γ."""
    match e:
        case Int():
            return "int"
        case Str():
            return "string"
        case Var(name):
            t = env.get(name)
            if t is None:
                raise CheckError(f"unbound variable '{name}'")
            return t
        case Add(left, right):
            l = check(left, env)
            r = check(right, env)
            if l == "int" and r == "int":
                return "int"
            if l == "string" and r == "string":
                return "string"
            raise CheckError(f"'+' needs int + int or string + string, got {l} + {r}")
        case Sub(left, right) | Mul(left, right):
            l = check(left, env)
            r = check(right, env)
            op = "sub" if isinstance(e, Sub) else "mul"
            if l != "int" or r != "int":
                raise CheckError(f"'{op}' needs int, int, got {l}, {r}")
            return "int"
        case Gt(left, right):
            l = check(left, env)
            r = check(right, env)
            if l != "int" or r != "int":
                raise CheckError(f"'>' needs int > int, got {l} > {r}")
            return "bool"
        case If(cond, then, else_):
            c = check(cond, env)
            if c != "bool":
                raise CheckError(f"if condition must be bool, got {c}")
            t1 = check(then, env)
            t2 = check(else_, env)
            if t1 != t2:
                raise CheckError(f"if branches differ: then is {t1}, else is {t2}")
            return t1
        case Let(name, value, body):
            t1 = check(value, env)
            return check(body, {**env, name: t1})
        case _:
            assert_never(e)


# ---------- Dynamic semantics: E ⊢ e ⇓ v ----------
Value = int | str | bool
VEnv = dict[str, Value]


class Stuck(Exception):
    """Raised when no MiniLang evaluation rule applies to an expression."""


def tag(v: Value) -> Type:
    # bool must be tested before int because bool is a subclass of int in Python.
    if type(v) is bool:
        return "bool"
    if type(v) is int:
        return "int"
    return "string"


def as_int(v: Value) -> int:
    """Require an actual int (not bool); otherwise the expression is stuck."""
    if type(v) is not int:
        raise Stuck(f"expected int, got {tag(v)} {v!r}")
    return v


def as_bool(v: Value) -> bool:
    """Require an actual bool; Python truthiness is not MiniLang truthiness."""
    if type(v) is not bool:
        raise Stuck(f"expected bool, got {tag(v)} {v!r}")
    return v


def evaluate(e: Expr, env: VEnv) -> Value:
    """Evaluate an expression under runtime environment E and return its value."""
    match e:
        case Int(value):
            # E-Int: an integer literal evaluates to itself.
            return value

        case Str(value):
            # E-Str: a string literal evaluates to itself.
            return value

        case Var(name):
            # E-Var: retrieve the variable from the current runtime environment.
            # Use membership rather than env.get(), because None is not a MiniLang value.
            if name not in env:
                raise Stuck(f"unbound variable '{name}'")
            return env[name]

        case Add(left, right):
            # E-Add: evaluate both operands, then allow int+int or string+string only.
            l = evaluate(left, env)
            r = evaluate(right, env)
            if type(l) is int and type(r) is int:
                return l + r
            if type(l) is str and type(r) is str:
                return l + r
            raise Stuck(f"'+' needs int + int or string + string, got {tag(l)} + {tag(r)}")

        case Sub(left, right):
            # E-Sub: both operands must be actual integers.
            l = as_int(evaluate(left, env))
            r = as_int(evaluate(right, env))
            return l - r

        case Mul(left, right):
            # E-Mul: both operands must be actual integers.
            # This prevents Python's string repetition, such as "a" * 2.
            l = as_int(evaluate(left, env))
            r = as_int(evaluate(right, env))
            return l * r

        case Gt(left, right):
            # E-Gt: compare two integers and return a boolean value.
            l = as_int(evaluate(left, env))
            r = as_int(evaluate(right, env))
            return l > r

        case If(cond, then, else_):
            # E-IfTrue / E-IfFalse: evaluate the condition first.
            # Only the selected branch is evaluated; the other branch is untouched.
            condition = as_bool(evaluate(cond, env))
            if condition:
                return evaluate(then, env)
            return evaluate(else_, env)

        case Let(name, value, body):
            # E-Let: evaluate the initializer in the OUTER environment.
            # Then make a fresh environment for the body. The original env is unchanged.
            v = evaluate(value, env)
            extended_env = {**env, name: v}
            return evaluate(body, extended_env)

        case _:
            assert_never(e)


def run(src: str) -> Value:
    """Run the full pipeline: parse -> type-check -> evaluate.

    Each stage starts with an empty environment. If parsing or type-checking
    raises an exception, evaluation is never started.
    """
    expr = parse(src)
    check(expr, {})
    return evaluate(expr, {})


# =====================================================================================
# INSTRUCTOR ZONE: DO NOT EDIT BELOW THIS LINE.
# These tests decide when a step is done.
# =====================================================================================


def show(e: Expr) -> str:
    """Print an expression tree with full parentheses."""
    match e:
        case Int(v):
            return str(v)
        case Str(v):
            return json.dumps(v)
        case Var(n):
            return n
        case Add(l, r):
            return f"({show(l)} + {show(r)})"
        case Sub(l, r):
            return f"({show(l)} - {show(r)})"
        case Mul(l, r):
            return f"({show(l)} * {show(r)})"
        case Gt(l, r):
            return f"({show(l)} > {show(r)})"
        case If(c, t, f):
            return f"(if {show(c)} then {show(t)} else {show(f)})"
        case Let(n, v, b):
            return f"(let {n} = {show(v)} in {show(b)})"
        case _:
            assert_never(e)


def describe(f: Callable[[], Value]) -> str:
    """Format a value or the exception raised while computing it."""
    try:
        return json.dumps(f())
    except CheckError as err:
        return f"CheckError: {err}"
    except Stuck as err:
        return f"Stuck: {err}"
    except ParseError as err:
        return f"ParseError: {err}"
    except Exception as err:
        return f"Error: {err}"


def is_stuck(f: Callable[[], Value]) -> tuple[bool, str]:
    """Return whether evaluation raised the expected Stuck exception."""
    try:
        return False, "no error, value " + json.dumps(f())
    except Stuck as err:
        return True, f"Stuck: {err}"
    except CheckError as err:
        return False, f"CheckError: {err}"
    except Exception as err:
        return False, f"Error: {err}"


# ---------- Try it (edit freely) ----------
try_it = 'let age = 20 in let name = "Ada" in if age > 18 then name else "minor"'
print("tree:  ", show(parse(try_it)))
print("type:  ", describe(lambda: check(parse(try_it), {})))
print("value: ", describe(lambda: evaluate(parse(try_it), {})))
print()


@dataclass(frozen=True)
class Row:
    group: str
    src: str
    expect: str
    want: Value | None = None


# Runtime environment used by the direct evaluate() tests.
RHO: VEnv = {"x": 10, "age": 20, "name": "Ada"}

TESTS: list[Row] = [
    # Step 1: literals, variables, arithmetic, comparison.
    Row("STEP 1", "42", "value", 42),
    Row("STEP 1", '"hi"', "value", "hi"),
    Row("STEP 1", "x", "value", 10),
    Row("STEP 1", "x + 5", "value", 15),
    Row("STEP 1", 'name + "!"', "value", "Ada!"),
    Row("STEP 1", "8 - 3 - 2", "value", 3),
    Row("STEP 1", "1 + 2 * 3", "value", 7),
    Row("STEP 1", "age > 18", "value", True),
    Row("STEP 1", "2 * 3 > 7", "value", False),
    Row("STEP 1", "y + 1", "stuck"),
    Row("STEP 1", "name + 1", "stuck"),
    Row("STEP 1", '"3" * 2', "stuck"),
    Row("STEP 1", "name > 1", "stuck"),
    Row("STEP 1", "1 - (2 > 1)", "stuck"),
    Row("STEP 1", "(1 > 0) + 1", "stuck"),
    # Step 2: if evaluates the condition and exactly one branch.
    Row("STEP 2", 'if age > 18 then name else "minor"', "value", "Ada"),
    Row("STEP 2", 'if age > 30 then name else "minor"', "value", "minor"),
    Row("STEP 2", 'if 2 > 1 then 1 else "a" * 2', "value", 1),
    Row("STEP 2", 'if 1 > 2 then "a" * 2 else 0', "value", 0),
    Row("STEP 2", 'if 1 > 2 then 1 else "a" * 2', "stuck"),
    Row("STEP 2", "if 1 then 2 else 3", "stuck"),
    Row("STEP 2", 'if age > 18 then 1 else "one"', "value", 1),
    # Step 3: let creates a local binding without changing the outer environment.
    Row("STEP 3", "let y = 5 in y * 2", "value", 10),
    Row("STEP 3", "let y = 5 in y + x", "value", 15),
    Row("STEP 3", "let x = 1 in x", "value", 1),
    Row("STEP 3", 'let x = 1 in let x = "s" in x + "!"', "value", "s!"),
    Row("STEP 3", "let x = x * 2 in x", "value", 20),
    Row("STEP 3", "let x = 10 in (let x = x + 1 in x) + x", "value", 21),
    Row("STEP 3", "(let k = 2 in k) + k", "stuck"),
    Row("STEP 3", "let k = 2 in (let k = k + 1 in k) + (let k = k * 10 in k)", "value", 23),
    Row("STEP 3", "let y = y in y", "stuck"),
    # Step 4: run parses, checks, then evaluates from empty environments.
    Row("STEP 4", 'let age = 20 in let name = "Ada" in if age > 18 then name else "minor"', "run", "Ada"),
    Row("STEP 4", 'let age = 17 in let name = "Ada" in if age > 18 then name else "minor"', "run", "minor"),
    Row("STEP 4", "let x = 10 in (let x = x + 1 in x) + x", "run", 21),
    Row("STEP 4", "if 1 >", "run_fails", "ParseError: unexpected eof at 6"),
    Row("STEP 4", 'if 2 > 1 then 10 else "minor"', "run_fails", "CheckError: if branches differ"),
    Row("STEP 4", '(if 2 > 1 then 10 else "minor") + 1', "run_fails", "CheckError: if branches differ"),
    Row("STEP 4", "x + 1", "run_fails", "CheckError: unbound variable 'x'"),
    Row("STEP 4", '1 + "a"', "run_fails", "CheckError: '+' needs"),
]


def run_row(row: Row) -> tuple[bool, str, str]:
    """Run one test row and return (passed, expected, actual)."""
    if row.expect == "value":
        got = describe(lambda: evaluate(parse(row.src), dict(RHO)))
        want = json.dumps(row.want)
        return got == want, want, got

    if row.expect == "stuck":
        ok, got = is_stuck(lambda: evaluate(parse(row.src), dict(RHO)))
        return ok, "Stuck", got

    if row.expect == "run":
        got = describe(lambda: run(row.src))
        want = json.dumps(row.want)
        return got == want, want, got

    got = describe(lambda: run(row.src))
    prefix = str(row.want)
    return got.startswith(prefix), prefix + " ...", got


missing = 0
for group in ["STEP 1", "STEP 2", "STEP 3", "STEP 4"]:
    rows = [r for r in TESTS if r.group == group]
    results = [(r, run_row(r)) for r in rows]
    failing = [(r, result) for r, result in results if not result[0]]
    passed = len(rows) - len(failing)
    print(f"{'PASS' if not failing else 'FAIL'}  {group:<8} {passed}/{len(rows)}")
    missing += len(failing)
    for row, (_, expected, got) in failing[:3]:
        src = row.src if len(row.src) <= 44 else row.src[:41] + "..."
        print(f"      {json.dumps(src):<46} expected {expected}")
        print(f"      {'':<46} got      {got}")
    if len(failing) > 3:
        print(f"      ... and {len(failing) - 3} more")

print()
print("DONE" if missing == 0 else f"not yet ({missing} test(s) to go)")
