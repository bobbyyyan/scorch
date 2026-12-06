import bisect
import dataclasses
import enum
import re
from typing import (
    TYPE_CHECKING,
    Dict,
    FrozenSet,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
    Type,
    TypeAlias,
    Union,
    cast,
)

from . import llir
from .diagnostics import CodegenError, CompileOptionsError
from .llir_traversal import (
    LLIRTraversalContext,
    LLIRRewriter,
    LLIRTraversalError,
    LLIRWalker,
    SUPPORTED_LLIR_EXPRESSION_NODE_TYPES,
    SUPPORTED_LLIR_NODE_TYPES,
    SUPPORTED_LLIR_STATEMENT_NODE_TYPES,
)
from ...exceptions import ScorchTypeError

if TYPE_CHECKING:
    from .compile_options import CompileOptions

LLIRStatementEmissionValue: TypeAlias = Union[
    llir.Stmt,
    Sequence["LLIRStatementEmissionValue"],
]

LLIREmissionValue: TypeAlias = Union[llir.Node, LLIRStatementEmissionValue, str]

#: Where a packaged header code generation placed sits in the text it emitted: the
#: header's file name, then its first and last line, counted from 1 in that text.
PackagedHeaderLines: TypeAlias = Tuple[Tuple[str, int, int], ...]


@dataclasses.dataclass(frozen=True)
class GeneratedSource:
    """A kernel's C++ as code generation emitted it, for its build request.

    ``text`` is what follows the preamble in the kernel's translation unit.
    ``packaged_header_lines`` holds, in order, the lines of ``text`` that are each
    packaged header code generation placed ahead of a function
    (``LLIRLowerer.packaged_header_lines``), recorded while the text was put together,
    so a compiler message about one of those lines names the header it is in. The
    build request takes them as they are (``utils._prepare_jit_build``): it reads no
    header file and searches the text for none.
    """

    text: str
    packaged_header_lines: PackagedHeaderLines = ()


EMITTED_LLIR_EXPRESSION_NODE_TYPES: Tuple[Type[llir.Expr], ...] = (
    SUPPORTED_LLIR_EXPRESSION_NODE_TYPES
)
EMITTED_LLIR_STATEMENT_NODE_TYPES: Tuple[Type[llir.Stmt], ...] = (
    SUPPORTED_LLIR_STATEMENT_NODE_TYPES
)
EMITTED_LLIR_NODE_TYPES: Tuple[Type[llir.Node], ...] = SUPPORTED_LLIR_NODE_TYPES

_ASSIGNMENT_CODEGEN_CONTEXT = LLIRTraversalContext(
    stage="C++ code generation",
    pass_name="emit_assignment",
)
_FIXED_STACK_ARRAY_CODEGEN_CONTEXT = LLIRTraversalContext(
    stage="C++ code generation",
    pass_name="emit_fixed_stack_array_decl",
)
_DIRECT_INIT_CODEGEN_CONTEXT = LLIRTraversalContext(
    stage="C++ code generation",
    pass_name="emit_direct_init",
)


_KERNEL_DTYPE_NAMES = frozenset(
    {
        "SCORCH_KERNEL_FLOAT32",
        "SCORCH_KERNEL_FLOAT64",
        "SCORCH_KERNEL_INT32",
        "SCORCH_KERNEL_INT64",
        "SCORCH_KERNEL_INT8",
        "SCORCH_KERNEL_UINT8",
        "SCORCH_KERNEL_FLOAT16",
        "SCORCH_KERNEL_BFLOAT16",
        "SCORCH_KERNEL_COMPLEX64",
        "SCORCH_KERNEL_COMPLEX128",
    }
)


# Exact escape table for a C++ string literal. Non-ASCII Unicode scalar values are
# emitted as UTF-8 octal escapes so the generated source and runtime bytes stay
# deterministic without depending on a source encoding.
_STRING_LITERAL_ESCAPES = {
    "\\": "\\\\",
    '"': '\\"',
    "\n": "\\n",
    "\t": "\\t",
    "\r": "\\r",
}


def _cpp_string_literal(value: str) -> str:
    """``value`` as a quoted, escaped C++ string literal.

    Printable ASCII passes through, non-ASCII Unicode scalar values are encoded as
    UTF-8 octal escapes, and the exact escape table covers supported controls. Every
    other character fails closed.
    """
    rendered = ['"']
    for character in value:
        escaped = _STRING_LITERAL_ESCAPES.get(character)
        if escaped is not None:
            rendered.append(escaped)
        elif " " <= character <= "~":
            rendered.append(character)
        elif ord(character) >= 0x80 and not 0xD800 <= ord(character) <= 0xDFFF:
            rendered.extend(f"\\{byte:03o}" for byte in character.encode("utf-8"))
        else:
            raise CodegenError(
                "Literal STRING value contains an unsupported character: "
                f"{character!r}",
                code="invalid_literal_value",
            )
    rendered.append('"')
    return "".join(rendered)


def _interface_identifier(value: object, owner: str) -> str:
    """``value``, an identifier, as the C string the interface table holds: quoted as a
    STRING literal is, so a non-ASCII name reaches scorch_ops' messages, and
    ``GeneratedKernel.function_name``, as the same UTF-8 bytes the kernel's own entry
    checks passed."""

    if type(value) is not str or not value.isidentifier():
        raise CodegenError(
            f"kernel interface {owner} must be an identifier; got {value!r}",
            code="invalid_llir_value",
        )
    return _cpp_string_literal(value)


def _interface_ints(values: object, owner: str) -> Tuple[int, ...]:
    if type(values) is not tuple or any(type(value) is not int for value in values):
        raise CodegenError(
            f"kernel interface {owner} must be a tuple of ints",
            code="invalid_llir_value",
        )
    return cast(Tuple[int, ...], values)


def _interface_dtype(value: object, owner: str) -> str:
    if value not in _KERNEL_DTYPE_NAMES:
        raise CodegenError(
            f"kernel interface {owner} must name a ScorchKernelDtype; got {value!r}",
            code="invalid_llir_value",
        )
    return cast(str, value)


# A generated kernel's parameter (llir.KERNEL_CALL) is spelled with this identifier when no
# other identifier of its function is the same, and otherwise with the first of
# scorch_call_1, scorch_call_2, ... that none is (_spell_kernel_call).
KERNEL_CALL_IDENTIFIER = "scorch_call"
# Where the parameter goes while its function is rendered: the character a raw statement
# writes for it (llir.RAW_KERNEL_CALL), which no other text of the function holds, since a
# string literal refuses it (_cpp_string_literal) and names are identifiers.
_KERNEL_CALL_SENTINEL = llir.RAW_KERNEL_CALL
# A universal character name ([lex.universal.char]: ``\u03C0``, ``\U000003C0``, and
# C++23's ``\u{3C0}`` and ``\N{GREEK SMALL LETTER PI}``), which in an identifier stands
# for the character it names.
_UNIVERSAL_CHARACTER_NAME = (
    r"\\(?:u\{[0-9A-Fa-f]+\}|u[0-9A-Fa-f]{4}|U[0-9A-Fa-f]{8}|N\{[^}\n]*\})"
)
# A character that may start or continue a C++ identifier ([lex.name]), as a superset
# that agrees with the compiler on every valid text: an ASCII letter, ``_``, ``$`` (which
# GCC and Clang accept), a universal character name, or any character outside ASCII that
# is not white space. A character outside ASCII that the compiler takes into an
# identifier (one of XID_Start such as U+2118, ``℘``, or of XID_Continue such as the
# combining mark U+0301) is taken in here too; one it takes into none stands next to an
# identifier in no valid text. White space outside ASCII (U+00A0) is white space to Clang,
# as is U+180E, which Unicode no longer counts as white space.
# Each set below is written as one negated class (every character but the rest of
# ASCII and white space), which the regular expression engine tests at once.
_IDENTIFIER_START = r"[^\x00-\x23\x25-\x40\x5b-\x5e\x60\x7b-\x7f\s\u180e]"
_IDENTIFIER_CHARACTER = rf"(?:{_IDENTIFIER_START}|{_UNIVERSAL_CHARACTER_NAME})"
# Such a character or an ASCII digit.
_IDENTIFIER_CONTINUE = r"[^\x00-\x23\x25-\x2f\x3a-\x40\x5b-\x5e\x60\x7b-\x7f\s\u180e]"
# A C++ identifier: such a character, then such characters and ASCII digits. Each run
# between universal character names is one repetition, which a backslash ends, so a
# text matches it one way and a failed whole match takes time linear in its length.
_IDENTIFIER = (
    rf"{_IDENTIFIER_CHARACTER}{_IDENTIFIER_CONTINUE}*"
    rf"(?:{_UNIVERSAL_CHARACTER_NAME}{_IDENTIFIER_CONTINUE}*)*"
)
# Every identifier of a text, comments and string literals included, so that a spelling
# chosen outside the set clashes with nothing.
_WORD = re.compile(_IDENTIFIER)
# An encoding prefix of a string or character literal ([lex.string], [lex.ccon]).
_ENCODING_PREFIX = r"(?:u8|[uUL])?"
# A preprocessing number ([lex.ppnumber]: 0.0f, 1e-3, 0x1Fu, 1'000, 0x1e+5), one
# character at a time so that an exponent's sign is taken after any letter.
_PREPROCESSING_NUMBER = (
    rf"\.?[0-9](?:[eEpP][+-]|'(?={_IDENTIFIER_CONTINUE}|{_UNIVERSAL_CHARACTER_NAME})|[.]"
    rf"|{_IDENTIFIER_CONTINUE}|{_UNIVERSAL_CHARACTER_NAME})*"
)
# The tokens of C++ text after its line splices are removed ([lex.phases], phases 1 to
# 3): a comment, which is white space; the start of a raw string literal, whose body is
# read in the text before its splices are removed (``_text_lexemes``); a string or
# character literal; or a lexeme: a preprocessing number ([lex.ppnumber]: 0.0f, 1e-3,
# 0x1Fu, 1'000), an identifier, ``::``, ``->``, or any other single character. A
# variable's name is a whole identifier lexeme, never part of a number, a comment or a
# literal.
_TEXT_TOKEN = re.compile(
    r"(?P<comment>//[^\n]*|/\*.*?\*/)"
    rf"|(?P<raw>{_ENCODING_PREFIX}R\")"
    r"|(?P<literal>"
    + _ENCODING_PREFIX
    + r'"(?:\\.|[^"\\\n])*"'
    + r"|"
    + _ENCODING_PREFIX
    + r"'(?:\\.|[^'\\\n])+')"
    + rf"|(?P<lexeme>{_PREPROCESSING_NUMBER}|{_IDENTIFIER}|::|->|\S)",
    re.DOTALL,
)
# The lexemes of text that holds no comment, literal, line splice or carriage return
# (no ``/``, quote, backslash or ``\r``): ``_TEXT_TOKEN``'s, read by one search.
_PLAIN_TOKEN = re.compile(rf"{_PREPROCESSING_NUMBER}|{_IDENTIFIER}|::|->|\S")
# The end of a line ([lex.phases], phase 1): GCC and Clang take a carriage return alone,
# or before a line feed, for one, as they take a line feed.
_NEW_LINE = re.compile(r"\r\n?")
# A backslash at the end of a line joins the line to the next ([lex.phases], phase 2);
# GCC and Clang accept white space between the two.
_LINE_SPLICE = re.compile(r"\\[ \t\v\f]*\n")
# A raw string literal's delimiter and opening parenthesis ([lex.string]): at most 16
# characters, none of them a space, a parenthesis, a backslash or a control character
# for white space. A double quote may be one.
_RAW_STRING_OPENING = re.compile(r"[^ ()\\\t\v\f\n]{0,16}\(")
# The lexeme a string or character literal stands as among a text's lexemes.
_LITERAL_LEXEME = '"'
# The lexemes after which a word is a member of a namespace, a class or an object.
_QUALIFYING = frozenset({"::", ".", "->"})


# The characters without which a text holds no comment, literal, line splice or
# carriage return (``_PLAIN_TOKEN``).
_NOT_PLAIN = ("/", '"', "'", "\\", "\r")
# The characters of ASCII that start no identifier lexeme (a backslash starts one only
# as a universal character name, which is longer than one character).
_NO_WORD_START = frozenset(
    chr(code) for code in range(128) if not (chr(code).isalpha() or chr(code) in "_$\\")
) | {"\u180e"}


def _raw_string_end(text: str, body: int) -> Optional[int]:
    """Where the raw string literal whose body starts at ``body`` of ``text`` (just past
    its opening double quote) ends, just past its closing one; None where no such
    literal does, which the compiler refuses."""

    opening = _RAW_STRING_OPENING.match(text, body)
    if opening is None:
        return None
    closing = ")" + text[body : opening.end() - 1] + '"'
    end = text.find(closing, opening.end())
    return None if end < 0 else end + len(closing)


def _text_lexemes(text: str) -> List[str]:
    """The lexemes of the C++ text ``text`` in order (``_TEXT_TOKEN``): its comments left
    out, as the white space they are, and each string or character literal standing as
    one lexeme, ``_LITERAL_LEXEME``, since nothing in it names anything.

    The text is read as the compiler reads it ([lex.phases], phases 1 to 3): each end of
    a line (``_NEW_LINE``) is a line feed, its line splices are removed
    (``_LINE_SPLICE``), and it is split into tokens, except in the body of a raw string
    literal, where splices are not removed ([lex.pptoken]): the body is read in the text
    as written, up to its closing delimiter. Text after a raw string literal the
    compiler refuses (no valid delimiter or no end) is read as identifiers alone, each
    a use of a name, which may mean more uses than the compiler would see and never
    fewer."""

    if not any(mark in text for mark in _NOT_PLAIN):
        return _PLAIN_TOKEN.findall(text)
    if "\r" in text:
        text = _NEW_LINE.sub("\n", text)
    splices = list(_LINE_SPLICE.finditer(text)) if "\\" in text else []
    # The position in ``joined`` of each splice, the characters removed up to and with
    # it, and where it ends in ``text``.
    at: List[int] = []
    removed: List[int] = []
    ends: List[int] = []
    if splices:
        pieces, previous, count = [], 0, 0
        for splice in splices:
            pieces.append(text[previous : splice.start()])
            at.append(splice.start() - count)
            count += splice.end() - splice.start()
            removed.append(count)
            ends.append(splice.end())
            previous = splice.end()
        pieces.append(text[previous:])
        joined = "".join(pieces)
    else:
        joined = text
    lexemes: List[str] = []
    position: Optional[int] = 0
    while position is not None:
        start, position = position, None
        for match in _TEXT_TOKEN.finditer(joined, start):
            kind = match.lastgroup
            if kind == "lexeme":
                lexemes.append(match.group())
            elif kind == "literal":
                lexemes.append(_LITERAL_LEXEME)
            elif kind == "raw":
                quote = match.end() - 1
                spliced_before = bisect.bisect_right(at, quote)
                body = (
                    quote + (removed[spliced_before - 1] if spliced_before else 0) + 1
                )
                end = _raw_string_end(text, body)
                if end is None:
                    lexemes.extend(_WORD.findall(text, body - 1))
                    lexemes.extend(_WORD.findall(joined, quote))
                    break
                lexemes.append(_LITERAL_LEXEME)
                within = bisect.bisect_right(ends, end)
                position = end - (removed[within - 1] if within else 0)
                break
    return lexemes


def _is_word(lexeme: str) -> bool:
    """Whether ``lexeme`` is an identifier (``_IDENTIFIER``)."""

    first = lexeme[0]
    return first not in _NO_WORD_START and (first != "\\" or len(lexeme) > 1)


def _identifier_named(word: str) -> str:
    """The identifier ``word`` spells: each universal character name in it replaced by
    the character it stands for, as the compiler and the macro inventory read it."""

    if "\\" not in word:
        return word
    from ..utils import _identifier

    return _identifier(word)


def _words(text: str) -> Set[str]:
    """Every identifier ``text`` spells (``_WORD``), comments and literals included, both
    as written and with its line splices removed, so that a name split across lines is
    one of them."""

    words = set(_WORD.findall(text))
    if "\\" in text:
        words.update(_WORD.findall(_LINE_SPLICE.sub("", _NEW_LINE.sub("\n", text))))
    return {_identifier_named(word) for word in words}


def _qualified_or_member(lexemes: Sequence[str], index: int) -> bool:
    """Whether the word ``lexemes[index]`` follows ``::``, ``.`` or ``->`` (a member of a
    namespace, a class or an object) or precedes ``::`` (a namespace or a type): such a
    word is found by qualified or member lookup ([basic.lookup.qual],
    [basic.lookup.class]) and never means a variable of the function."""

    return (index > 0 and lexemes[index - 1] in _QUALIFYING) or (
        index + 1 < len(lexemes) and lexemes[index + 1] == "::"
    )


def _free_spelling(name: str, used: Set[str], occupied: FrozenSet[str]) -> str:
    """``name``, or the first of ``name_1``, ``name_2``, ... that is not in ``used``
    (the words of the function), not in ``occupied`` (the other names of the kernel's
    translation unit: its macros) and not reserved to C++ (``_reserved_to_cpp``)."""

    spelling = name
    suffix = 0
    while spelling in used or spelling in occupied or _reserved_to_cpp(spelling):
        suffix += 1
        spelling = f"{name}_{suffix}"
    return spelling


def _spell_kernel_call(text: str, occupied: FrozenSet[str]) -> Tuple[str, str]:
    """``text``, a kernel's function rendered with the sentinel in place of its parameter,
    with the parameter spelled by an identifier that no other word of ``text`` and no
    name of ``occupied`` (the translation unit's macros) is; and that spelling.

    A tensor, index or workspace may have any name, and lowering derives more names from
    each (``<tensor>_shape``, ``p<tensor>0``); a fixed spelling would be redeclared by a
    top-level workspace of that name, or shadowed by a local inside a loop, and the calls
    to csrc/kernel_runtime.h's helpers would then pass that variable. A macro of that
    name would replace the parameter's every spelling.
    """

    used = _words(text.replace(_KERNEL_CALL_SENTINEL, " "))
    spelling = _free_spelling(KERNEL_CALL_IDENTIFIER, used, occupied)
    return text.replace(_KERNEL_CALL_SENTINEL, spelling), spelling


# Identifiers codegen writes itself, outside every LLIR declaration (the atomic
# work-sharing loop's start, end and counter). While a function is rendered each is
# written between two of these characters, which no C++ text holds, and spelled once the
# function's text is complete (_spell_temporaries): by its own name when no word of the
# function is that name, else by the first of name_1, name_2, ... that none is.
_TEMPORARY_MARK = "\x01"
_TEMPORARY = re.compile("\x01([^\x01]*)\x01")


def _spell_temporaries(
    text: str, occupied: FrozenSet[str]
) -> Tuple[str, Tuple[str, ...]]:
    """``text``, a function rendered with codegen's own identifiers marked
    (``_TEMPORARY_MARK``), with each spelled by a name no other word of ``text`` and no
    name of ``occupied`` (the translation unit's macros) is; and those spellings.

    A loop variable, an extent or a workspace may have any name the caller's names give
    it, so a fixed name for an identifier codegen introduces can be the name of one of
    them: an index named ``_end`` was compared with itself, and its loop ran zero times.
    A macro of that name would replace the identifier's every spelling.
    """

    names = list(dict.fromkeys(_TEMPORARY.findall(text)))
    if not names:
        return text, ()
    used = _words(_TEMPORARY.sub(" ", text).replace(_KERNEL_CALL_SENTINEL, " "))
    spellings = {}
    for name in names:
        spelling = _free_spelling(name, used, occupied)
        used.add(spelling)
        spellings[name] = spelling
    return (
        _TEMPORARY.sub(lambda match: spellings[match.group(1)], text),
        tuple(spellings.values()),
    )


_NAME_ANALYSIS_CONTEXT = LLIRTraversalContext(
    stage="C++ code generation",
    pass_name="analyze_generated_names",
)


class _LoopForm(enum.Enum):
    """The C++ a for loop renders as (``LLIRLowerer.lower_loop_construct``), which
    decides the scope and the order of each of its parts:

    - ``PLAIN``: the ``for`` statement.
    - ``PRAGMAS``: ``before_parallel_body``, then the loop's pragmas (``#pragma omp
      parallel for`` with its ``num_threads`` and ``schedule`` clauses, ``#pragma
      unroll``, ``#pragma omp simd``), then the ``for`` statement.
    - ``PARALLEL_REGION``: ``before_parallel_body``, then ``#pragma omp parallel``
      (its ``num_threads`` clause) and a block holding ``pre_parallel_body``,
      ``#pragma omp for`` (its ``schedule`` clause), the ``for`` statement and
      ``post_parallel_body``.
    - ``ATOMIC``: ``before_parallel_body``, the shared counter, then ``#pragma omp
      parallel`` (its ``num_threads`` clause) and a block holding
      ``pre_parallel_body``, a ``while`` loop whose block claims chunks of the
      iteration space from the counter (reading the chunk size and the bound) and holds
      the ``for`` statement over one chunk, and ``post_parallel_body``. The ``for``
      statement declares the loop's variable from the chunk's start, not from the
      loop's ``init``.

    A field a form does not render (``_UNRENDERED_LOOP_FIELDS``) must be empty.
    """

    PLAIN = "plain"
    PRAGMAS = "pragmas"
    PARALLEL_REGION = "parallel region"
    ATOMIC = "atomic work sharing"


def _for_loop_form(loop: llir.ForLoop) -> _LoopForm:
    if getattr(loop, "_use_atomic_scheduling", False):
        return _LoopForm.ATOMIC
    if loop.omp_parallel_for and (loop.pre_parallel_body or loop.post_parallel_body):
        return _LoopForm.PARALLEL_REGION
    if loop.omp_parallel_for or loop.unroll or loop.simd:
        return _LoopForm.PRAGMAS
    return _LoopForm.PLAIN


_UNRENDERED_LOOP_FIELDS = {
    _LoopForm.PLAIN: (
        "before_parallel_body",
        "pre_parallel_body",
        "post_parallel_body",
    ),
    _LoopForm.PRAGMAS: ("pre_parallel_body", "post_parallel_body"),
    _LoopForm.PARALLEL_REGION: (),
    _LoopForm.ATOMIC: (),
}
# The nodes whose ``var`` field declares a variable.
_DECLARING_NODES = (
    llir.VarDecl,
    llir.VarInit,
    llir.DirectInit,
    llir.ForLoopAuto,
    llir.LambdaDef,
)


def _type_words(data_type: llir.DataType) -> FrozenSet[str]:
    """The identifiers ``data_type``'s C++ spelling looks up unqualified (``int64_t``,
    ``size_t``, ``coo_workspace``, ``ScorchKernelCall``): a variable of one of these
    names in scope hides the type from a declaration or cast that spells it there. A
    name after ``::`` is looked up in its namespace, and a name before ``::`` among
    namespaces and types only ([basic.lookup.qual]), so neither can be hidden by a
    variable."""

    if data_type is llir.DataType.NO_TYPE:
        return frozenset()
    lexemes = _text_lexemes(data_type.value)
    return frozenset(
        lexeme
        for index, lexeme in enumerate(lexemes)
        if _is_word(lexeme)
        and not _qualified_or_member(lexemes, index)
        and lexeme not in llir.CPP_KEYWORDS
    )


# The words of each type, by type; a member ``DataType`` makes on demand (a rank-N
# coordinate workspace, ``DataType._missing_``) is added at its first use.
_TYPE_WORDS: Dict[llir.DataType, FrozenSet[str]] = {
    data_type: _type_words(data_type) for data_type in llir.DataType
}
# Every identifier the spelling of some LLIR type looks up unqualified. A member made on
# demand spells only words of the listed members (``coo_workspace`` and their scalars).
_TYPE_NAMES: FrozenSet[str] = frozenset().union(*_TYPE_WORDS.values())


def _words_of_type(data_type: llir.DataType) -> FrozenSet[str]:
    words = _TYPE_WORDS.get(data_type)
    if words is None:
        words = _TYPE_WORDS[data_type] = _type_words(data_type)
    return words


# The type codegen spells itself inside a function, outside every LLIR type: the counter
# and the chunk bounds of the atomic work-sharing loop (_LoopForm.ATOMIC).
_ATOMIC_LOOP_TYPE_WORDS = _TYPE_WORDS[llir.DataType.INT64]
# Identifiers the preprocessor or the compiler gives a meaning of its own without
# defining them as macros, so a macro listing (-dM) omits them: the C++ standard's
# predefined macros whose value changes in the text ([cpp.predefined]), the operators of
# the preprocessor ([cpp.cond], [cpp.pragma.op]) and of a variadic macro
# ([cpp.replace]), a function's own name ([dcl.fct.def.general]); and those GCC's and
# Clang's manuals add ("Common Predefined Macros", "Function Names as Strings", the
# feature-checking macros).
_PREDEFINED_IDENTIFIERS = frozenset(
    {
        "__DATE__",
        "__FILE__",
        "__LINE__",
        "__TIME__",
        "__VA_ARGS__",
        "__VA_OPT__",
        "_Pragma",
        "__has_include",
        "__has_cpp_attribute",
        "__func__",
        "__BASE_FILE__",
        "__COUNTER__",
        "__FILE_NAME__",
        "__INCLUDE_LEVEL__",
        "__TIMESTAMP__",
        "__FUNCTION__",
        "__PRETTY_FUNCTION__",
        "__has_attribute",
        "__has_builtin",
        "__has_c_attribute",
        "__has_declspec_attribute",
        "__has_embed",
        "__has_extension",
        "__has_feature",
        "__has_include_next",
        "__has_warning",
        "__is_identifier",
    }
)


def _reserved_to_cpp(name: str) -> bool:
    """Whether ``name`` is never chosen as a spelling: a keyword or an alternative
    token, an identifier the preprocessor or compiler predefines
    (``_PREDEFINED_IDENTIFIERS``), or a type name the spelling of some LLIR type looks
    up (``_TYPE_NAMES``)."""

    return (
        name in llir.CPP_KEYWORDS
        or name in _PREDEFINED_IDENTIFIERS
        or name in _TYPE_NAMES
    )


def _means_something_else(name: str, analysis: "_NameAnalysis") -> bool:
    """Whether a variable named ``name`` cannot keep that name in ``analysis``'s
    function: a keyword or an alternative token, an identifier the preprocessor or
    compiler predefines (``_PREDEFINED_IDENTIFIERS``), or a type name the function's
    C++ spells (``_NameAnalysis.type_words``), which the variable would hide. A type
    name the function never spells is free for a variable, as C++ has it."""

    return (
        name in llir.CPP_KEYWORDS
        or name in _PREDEFINED_IDENTIFIERS
        or name in analysis.type_words
    )


class _Binding:
    """One variable a function declares (one declaration; identity is the object): the
    name lowering gave it, and what the function's uses of that name require of a
    renaming."""

    __slots__ = ("name", "callable", "in_text", "hides_call")

    def __init__(self, name: str, callable_: bool, in_text: bool) -> None:
        self.name = name
        # It can hold a callable object (_may_be_called): a call by its name where it
        # is the innermost variable of that name in scope calls it, as C++ has it.
        self.callable = callable_
        # Its name is written in text codegen copies unchanged: a raw statement declares
        # or reads it, or a loop clause, a member call's name, or a variable or literal
        # whose text is an expression reads it. No renaming reaches that text.
        self.in_text = in_text
        # A call in its scope means a function of its name declared outside the
        # generated function, which the variable hides there.
        self.hides_call = False


# The types that say nothing of what a variable holds: deduced (``auto``, ``auto&``,
# ``const auto&``) or not given.
_UNKNOWN_TYPES = frozenset(
    {
        llir.DataType.AUTO,
        llir.DataType.AUTO_REF,
        llir.DataType.CONST_AUTO_REF,
        llir.DataType.NO_TYPE,
        None,
    }
)


def _may_be_called(var: object) -> bool:
    """Whether a variable declared as ``var`` can hold a callable object: its type is
    deduced or unknown (``_UNKNOWN_TYPES``: a lambda, an object a factory returned).
    Every other LLIR type is one no call applies to: an arithmetic type, a string, a
    workspace, a span, a vector, an array, or a pointer to one of them."""

    if type(var) is not llir.Var:
        return True
    return getattr(var, "type", None) in _UNKNOWN_TYPES


class _NameAnalysis(LLIRWalker):
    """The C++ block scopes of a function, the variable each declaration introduces
    (``_Binding``) and the variable each use of a name means there, to find the names
    whose C++ meaning differs from the one lowering gave them.

    Lowering derives a variable's name from the caller's names (an extent
    ``<tensor><level>_size``, a loop variable the index's own name), so two of the
    caller's names can give two variables one name: an index named ``data1_size`` over
    a tensor named ``data``. The inner declaration hides the outer one, every use below
    it reads the inner one, and the kernel computes a wrong result without an error.
    ``hiding`` holds each name declared where a variable of that name is already in
    scope; ``self_reads`` each name whose declaration's initializer reads the variable
    being declared (in C++ the new name is in scope in its own initializer).

    One construct hides names on purpose: a lambda (``llir.LambdaDef``) holds one loop
    nest that several call sites run with their own data. The parallel chunk assembly of
    the new compiler passes a chunk's result buffers as the lambda's parameters and
    declares the result's position cursors again at the top of its body, under the names
    the enclosing function gives them; its parallel arm calls the lambda once per chunk,
    and its serial arm runs the original loop nest on the function's own buffers. A
    lambda's parameters and the declarations directly in its body may therefore hide the
    enclosing function's variables (an initializer that reads the hidden variable is
    still a self-read); they may not hide each other, and a declaration nested deeper in
    the lambda may hide nothing.

    Each use of a name is resolved as C++ resolves it where it is written: to the
    innermost declaration of that name in scope at that point. ``sites`` maps the path
    (``LLIRWalker``'s) of every node that spells a variable's name, its declaration
    included, to that variable: a read (``llir.Var``), a call of a callable object the
    function declares, a fixed-size array's declaration. A call by one identifier is
    resolved as ``llir.FunctionCall.local_callable`` says (``_resolve_call``): a call of
    a function declared outside the generated function marks every variable of its
    name in scope there as hiding it (``_Binding.hides_call``), the enclosing blocks'
    and a lambda's captures included. A range-based ``for`` loop's range is read before
    its variable is declared.

    Also recorded: every declared name (``declared``); the names read where no
    declaration of them is in scope (``free``: macros, the preamble's globals); the
    functions declared outside the generated function that it calls (``calls``); the
    calls of a local callable with no variable of its name in scope
    (``unbound_local_calls``); the calls whose meaning C++ leaves open
    (``ambiguous_calls``: the innermost variable of the name cannot be called and one
    further out can); the words of text codegen writes unchanged (``text_words``: a
    ``RawStmt``'s code, a loop's OpenMP clauses, a qualified or member call's name, a
    qualified name, a variable or literal whose text is not one identifier), each word
    also resolved to the variable it would mean there (``_Binding.in_text``) or, when
    none is in scope, recorded in ``free_text``; the identifiers the function spells
    that no variable lookup reaches (``non_variable_words``: members of objects,
    classes and namespaces, and namespaces); the identifiers the function's C++ looks
    up as types (``type_words``: those of each LLIR type it holds, those of its text,
    and the atomic work-sharing loop's own); and the packaged headers of the types named
    (``headers``), which are part of the kernel's translation unit.

    Scopes and order follow the C++ the function renders as: the function's
    parameters; each statement list a node renders as a block (a loop's, a branch's, a
    lambda's body); a lambda's parameters; and the parts of a ``for`` loop, in the
    order and the blocks of its form (``_LoopForm``): what renders ahead of the loop,
    the OpenMP clauses where their pragma is, the parallel region's block, the block
    of the loop that claims chunks, the ``for`` statement's own scope holding its
    variable, read by its condition and update. A statement list nested in a list
    renders in the same block. A ``RawStmt`` declares the names its ``declares``
    lists.
    """

    _BLOCKS = frozenset({"body", "then_body", "else_body"})

    def __init__(self) -> None:
        super().__init__(_NAME_ANALYSIS_CONTEXT)
        self.scopes: List[Dict[str, _Binding]] = []
        self.bindings: List[_Binding] = []
        self.sites: Dict[Tuple[str, ...], _Binding] = {}
        self.declared: Set[str] = set()
        self.hiding: Set[str] = set()
        self.self_reads: Set[str] = set()
        self.free: Set[str] = set()
        self.calls: Set[str] = set()
        self.unbound_local_calls: Set[str] = set()
        self.ambiguous_calls: Set[str] = set()
        self.text_words: Set[str] = set()
        self.free_text: Set[str] = set()
        # Each call by one identifier that reaches a function outside the generated one,
        # by its name: the call nodes' paths (``_with_own_function_name``).
        self.outside_call_sites: Dict[str, List[Tuple[str, ...]]] = {}
        # For each text written as C++ (a raw statement, a loop's clause text): its words,
        # and every variable in scope where it stands. A macro it spells may expand to a
        # read of any of them (``LLIRLowerer._with_unambiguous_names``).
        self.verbatim_texts: List[Tuple[FrozenSet[str], Tuple[_Binding, ...]]] = []
        self.non_variable_words: Set[str] = set()
        self.type_words: Set[str] = set()
        self.headers: Set[str] = set()
        self._redirected: List[Optional[Dict[str, _Binding]]] = []
        # id of a lambda's parameter scope or body scope -> the position in
        # self.scopes of the lambda's parameter scope: a declaration there is checked
        # against the lambda's own scopes only. Every other scope is checked against
        # all the scopes enclosing it.
        self._lambda_floor: Dict[int, int] = {}
        self._nodes: List[llir.Node] = []
        # The variables whose initializer is being walked.
        self._initializing: List[Optional[_Binding]] = []
        # The range-based for loops whose range is being walked, with their paths:
        # their variable is declared when their body begins.
        self._range_loops: List[Tuple[llir.ForLoopAuto, Tuple[str, ...]]] = []

    def _push(self, scope: Dict[str, _Binding]) -> None:
        self.scopes.append(scope)

    def _pop(self) -> Dict[str, _Binding]:
        popped = self.scopes.pop()
        self._lambda_floor.pop(id(popped), None)
        return popped

    def _declare(
        self,
        name: object,
        *,
        callable_: bool,
        site: Optional[Tuple[str, ...]],
        in_text: bool = False,
    ) -> Optional[_Binding]:
        if type(name) is not str or name == llir.KERNEL_CALL:
            return None
        target = self.scopes[-1]
        floor = self._lambda_floor.get(id(target), 0)
        if any(name in names for names in self.scopes[floor:]):
            self.hiding.add(name)
        binding = _Binding(name, callable_, in_text)
        target[name] = binding
        self.bindings.append(binding)
        self.declared.add(name)
        if site is not None:
            self.sites[site] = binding
        return binding

    def _resolve(self, name: str) -> Optional[_Binding]:
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        return None

    def _visible(self, name: str) -> List[_Binding]:
        """Every variable named ``name`` in scope where the walk is, innermost first: the
        enclosing blocks' too, and a lambda's captures (every lambda codegen writes
        captures by reference)."""

        return [scope[name] for scope in reversed(self.scopes) if name in scope]

    def _resolve_call(
        self,
        name: str,
        local_callable: Optional[bool],
        site: Optional[Tuple[str, ...]],
    ) -> None:
        """A call by the identifier ``name`` where the walk is, written at ``site`` (a
        ``FunctionCall`` node's path) or in text codegen copies unchanged (``site``
        None), resolved as ``llir.FunctionCall.local_callable`` says.

        True: the innermost variable of that name, which must be in scope. False: the
        function of that name declared outside the generated function, which every
        variable of the name in scope would hide from the call, the outer ones once the
        inner ones are renamed. None: the innermost variable of that name when it can be
        called (``_Binding.callable``), as C++'s lookup has it; else the function
        outside, unless a variable further out can be called, which leaves the call's
        meaning open (``ambiguous_calls``). Text cannot say which it means, so a call in
        text is resolved as None says; a variable it calls keeps its name
        (``_Binding.in_text``)."""

        visible = self._visible(name)
        if local_callable is True:
            if not visible:
                self.unbound_local_calls.add(name)
            elif site is None:
                visible[0].in_text = True
            else:
                self.sites[site] = visible[0]
            return
        if local_callable is None and visible:
            if visible[0].callable:
                if site is None:
                    visible[0].in_text = True
                else:
                    self.sites[site] = visible[0]
                return
            if any(binding.callable for binding in visible[1:]):
                self.ambiguous_calls.add(name)
                return
        self.calls.add(name)
        if site is not None:
            self.outside_call_sites.setdefault(name, []).append(site)
        for binding in visible:
            binding.hides_call = True

    def _read_word(self, word: str, declares: FrozenSet[str]) -> None:
        """A word of text codegen writes unchanged, in a text that declares
        ``declares``."""

        self.text_words.add(word)
        if word in _TYPE_NAMES and word not in declares:
            self.type_words.add(word)

    def _read_text(
        self, text: str, declares: Sequence[str] = (), verbatim: bool = False
    ) -> None:
        """Text written unchanged where the walk is, which declares ``declares`` (a raw
        statement's, read before they are declared): each of its words is a name that
        the renaming cannot reach.

        The words are its identifiers (``_IDENTIFIER``, each read as the identifier it
        spells, ``_identifier_named``), outside its comments and literals, which name
        nothing (``_text_lexemes``). A word after ``::``, ``.`` or ``->``, or before
        ``::`` (``_qualified_or_member``) never means a variable of the function
        (``non_variable_words``). A word followed by ``(`` calls what C++'s lookup gives
        it there (``_resolve_call``). Any other word may mean a variable in scope
        (``_Binding.in_text``). A word that names an LLIR type is that type wherever no
        variable of its name is meant, which the text cannot say: it counts as spelled
        (``type_words``) unless the text declares it.

        A word the text declares means that declaration after it. Where else the
        declaration stands in the text is unknown: a use ahead of it means the variable
        of that name in scope outside the text, which C++ looks up at the point of use.
        So when the word is spelled more than once (its declaration and a use), that
        variable is read by the text too (``_Binding.in_text``): it keeps its name, or
        the function is refused where it cannot.

        The text is split into lexemes once, a word's neighbours are the lexemes beside
        it, and the declared names are a set, so the work is linear in the text's
        length and in the number of its declarations. What a word records is
        the same at each of its uses of one kind in one text (the scopes do not change
        within it), so each word is read once per kind of use.

        Text written as C++ (``verbatim``: a raw statement, a loop's clause text) is
        recorded with every variable in scope where it stands (``verbatim_texts``): a
        macro it spells can expand to a read of any of them, which no word of the text
        shows."""

        declared = frozenset(declares)
        lexemes = _text_lexemes(text)
        last = len(lexemes) - 1
        words: Set[str] = set()
        qualified: Set[str] = set()
        called: Set[str] = set()
        read: Set[str] = set()
        spelled: Dict[str, int] = {}
        for index, lexeme in enumerate(lexemes):
            first = lexeme[0]
            if first in _NO_WORD_START or (first == "\\" and len(lexeme) == 1):
                continue
            word = _identifier_named(lexeme) if "\\" in lexeme else lexeme
            words.add(word)
            following = lexemes[index + 1] if index < last else ""
            if (index and lexemes[index - 1] in _QUALIFYING) or following == "::":
                if word not in qualified:
                    qualified.add(word)
                    self._read_word(word, declared)
                    self.non_variable_words.add(word)
                continue
            if word in declared:
                spelled[word] = spelled.get(word, 0) + 1
                if word not in read:
                    read.add(word)
                    self._read_word(word, declared)
                continue
            if following == "(" and word not in llir.CPP_KEYWORDS:
                if word not in called:
                    called.add(word)
                    self._read_word(word, declared)
                    self._resolve_call(word, None, None)
                continue
            if word in read:
                continue
            read.add(word)
            self._read_word(word, declared)
            binding = self._resolve(word)
            if binding is None:
                self.free_text.add(word)
            else:
                binding.in_text = True
        for word, count in spelled.items():
            if count > 1:
                outside = self._resolve(word)
                if outside is not None:
                    outside.in_text = True
        if verbatim:
            visible = tuple(
                binding for scope in self.scopes for binding in scope.values()
            )
            self.verbatim_texts.append((frozenset(words), visible))

    def _read_loop_text(self, loop: llir.ForLoop, field: str) -> None:
        text = getattr(loop, field, None)
        if type(text) is str:
            self._read_text(text, verbatim=True)

    def _read_schedule(self, loop: llir.ForLoop) -> None:
        # The schedule clause renders the adaptive chunk when there is one, else the
        # static schedule (LLIRLowerer._omp_schedule_clause).
        self._read_loop_text(
            loop, "omp_chunk_expr" if loop.omp_chunk_expr else "omp_schedule"
        )

    def visit_for_loop(self, node: llir.ForLoop, path: Tuple[str, ...]) -> None:
        # The loop's parts in the order and the scopes of the C++ it renders as
        # (_LoopForm), not in the walker's order, which reads the loop's header ahead
        # of the statements a parallel region renders before it.
        form = _for_loop_form(node)
        region = form in (_LoopForm.PARALLEL_REGION, _LoopForm.ATOMIC)
        if form is not _LoopForm.PLAIN:
            self._walk_optional_statements(
                node.before_parallel_body, path + ("before_parallel_body",)
            )
        if region or (form is _LoopForm.PRAGMAS and node.omp_parallel_for):
            self._read_loop_text(node, "omp_num_threads")
        if form is _LoopForm.PRAGMAS and node.omp_parallel_for:
            self._read_schedule(node)
        if region:
            self._push({})
            self._walk_optional_statements(
                node.pre_parallel_body, path + ("pre_parallel_body",)
            )
        if form is _LoopForm.PARALLEL_REGION:
            self._read_schedule(node)
        if form is _LoopForm.ATOMIC:
            self.type_words.update(_ATOMIC_LOOP_TYPE_WORDS)
            self._push({})
            self._read_loop_text(node, "_atomic_chunk_var")
            self._read_loop_text(node, "_loop_bound")
        self._push({})
        if node.init is not None:
            self._walk_for_loop_init(node.init, path + ("init",))
        elif form is _LoopForm.ATOMIC:
            # Codegen declares the chunk's loop variable itself, as ``i``.
            self._declare("i", callable_=False, site=None, in_text=True)
        self._walk_expr(node.cond, path + ("cond",))
        self._walk_for_loop_update(node.update, path + ("update",))
        self._walk_statements(node.body, path + ("body",))
        self._pop()
        if form is _LoopForm.ATOMIC:
            self._pop()
        if region:
            self._walk_optional_statements(
                node.post_parallel_body, path + ("post_parallel_body",)
            )
            self._pop()

    def _is_declaration(self, path: Tuple[str, ...]) -> bool:
        if not self._nodes or not path:
            return False
        parent = self._nodes[-1]
        if type(parent) in _DECLARING_NODES and path[-1] == "var":
            return True
        if len(path) >= 2 and (
            (type(parent) is llir.LambdaDef and path[-2] == "params")
            or (type(parent) is llir.Function and path[-2] == "args")
        ):
            return True
        return False

    def _record_type(self, data_type: llir.DataType) -> None:
        self.type_words.update(_words_of_type(data_type))
        header = data_type.packaged_header()
        if header is not None:
            self.headers.add(header)

    def _record_types(self, node: llir.Node) -> None:
        # Every type a node holds, whether it renders it or not (a variable's type
        # renders at its declaration only): a superset of the types the function spells.
        for value in getattr(node, "__dict__", {}).values():
            kind = type(value)
            if kind is llir.DataType:
                self._record_type(value)
            elif kind is tuple:
                for item in value:
                    if type(item) is llir.DataType:
                        self._record_type(item)

    def enter_node(self, node: llir.Node, path: Tuple[str, ...]) -> None:
        kind = type(node)
        self._record_types(node)
        if kind is llir.Var:
            name = cast(llir.Var, node).name
            if name == llir.KERNEL_CALL or self._is_declaration(path):
                pass
            elif not name.isidentifier():
                # An expression written as a variable's name.
                self._read_text(name)
            else:
                binding = self._resolve(name)
                if binding is None:
                    self.free.add(name)
                else:
                    self.sites[path] = binding
                    if any(binding is pending for pending in self._initializing):
                        self.self_reads.add(name)
        elif kind is llir.Literal:
            literal = cast(llir.Literal, node)
            if (
                type(literal.value) is str
                and literal.data_type is not llir.DataType.STRING
            ):
                self._read_text(literal.value)
        elif kind is llir.QualifiedName:
            # Qualified lookup never finds a variable of the function; the words are
            # still names of the text.
            qualified = cast(llir.QualifiedName, node)
            words = _words(f"{qualified.namespace} {qualified.name}")
            self.text_words.update(words)
            self.non_variable_words.update(words)
        elif kind in (llir.MemberAccess, llir.MemberCall, llir.MemberCallStmt):
            # A member of the object (``info.st_mtime``): member lookup never finds a
            # variable of the function, but the preprocessor replaces the word all the
            # same where it is a macro.
            self.non_variable_words.add(getattr(node, "member"))
        elif kind is llir.Function:
            self._push({})
            for index, argument in enumerate(cast(llir.Function, node).args):
                self._declare(
                    getattr(argument, "name", None),
                    callable_=_may_be_called(argument),
                    site=path + ("args", f"[{index}]"),
                )
        elif kind is llir.ForLoopAuto:
            self._push({})
            self._range_loops.append((cast(llir.ForLoopAuto, node), path))
        elif kind is llir.LambdaDef:
            lambda_def = cast(llir.LambdaDef, node)
            self._declare(lambda_def.var.name, callable_=True, site=path + ("var",))
            parameters: Dict[str, _Binding] = {}
            self._push(parameters)
            self._lambda_floor[id(parameters)] = len(self.scopes) - 1
            for index, parameter in enumerate(lambda_def.params):
                self._declare(
                    getattr(parameter, "name", None),
                    callable_=_may_be_called(parameter),
                    site=path + ("params", str(index)),
                )
        elif kind in (llir.VarDecl, llir.VarInit, llir.DirectInit):
            var = getattr(node, "var", None)
            binding = self._declare(
                getattr(var, "name", None),
                callable_=_may_be_called(var),
                site=path + ("var",),
            )
            if kind is not llir.VarDecl:
                self._initializing.append(binding)
        elif kind is llir.FixedStackArrayDecl:
            self._declare(
                cast(llir.FixedStackArrayDecl, node).name, callable_=False, site=path
            )
        elif kind is llir.RawStmt:
            raw = cast(llir.RawStmt, node)
            # Read against the scopes outside it: a word it declares means its own
            # declaration, or, ahead of it, the variable of that name outside
            # (``_read_text``).
            self._read_text(raw.code, raw.declares, verbatim=True)
            for name in raw.declares:
                # Its type is in the text, unknown here.
                self._declare(name, callable_=True, site=None, in_text=True)
        elif kind in (llir.FunctionCall, llir.FunctionCallStmt):
            call = cast(llir.FunctionCall, node)
            if call.name.isidentifier():
                self._resolve_call(
                    call.name, getattr(call, "local_callable", None), path
                )
            else:
                # A qualified or member call (std::min, wksp.insert).
                self._read_text(call.name)
        self._nodes.append(node)

    def leave_node(self, node: llir.Node, path: Tuple[str, ...]) -> None:
        self._nodes.pop()
        kind = type(node)
        if kind in (llir.VarInit, llir.DirectInit):
            self._initializing.pop()
        elif kind in (llir.Function, llir.ForLoopAuto, llir.LambdaDef):
            self._pop()

    def enter_statement_sequence(self, statements, path: Tuple[str, ...]) -> None:
        field = path[-1] if path else ""
        if (
            field == "body"
            and self._range_loops
            and self._nodes
            and self._nodes[-1] is self._range_loops[-1][0]
        ):
            # A range-based for loop's variable, in the loop's own scope, after its
            # range has been read in the enclosing one.
            loop, loop_path = self._range_loops.pop()
            self._declare(
                loop.var.name,
                callable_=_may_be_called(loop.var),
                site=loop_path + ("var",),
            )
        if field in self._BLOCKS or (len(path) >= 2 and path[-2] == "then_body_list"):
            block: Dict[str, _Binding] = {}
            # A lambda's body: the scope on top is the lambda's parameter scope.
            lambda_floor = (
                self._lambda_floor.get(id(self.scopes[-1]))
                if field == "body" and self.scopes
                else None
            )
            if lambda_floor is not None and lambda_floor == len(self.scopes) - 1:
                self._lambda_floor[id(block)] = lambda_floor
            self._push(block)
            self._redirected.append(None)
        else:
            # A nested list, or a list a loop renders in a scope visit_for_loop
            # entered for it (before_parallel_body, pre_parallel_body,
            # post_parallel_body).
            self._redirected.append(self.scopes[-1] if self.scopes else None)

    def leave_statement_sequence(self, statements, path: Tuple[str, ...]) -> None:
        if self._redirected.pop() is None:
            self._pop()


def _analyze_names(value: llir.Function) -> _NameAnalysis:
    analysis = _NameAnalysis()
    analysis.walk(value)
    return analysis


def _hidden_declaration(function: llir.Function) -> Optional[str]:
    """A name ``function`` declares where a variable of that name is already in scope
    (``_NameAnalysis.hiding``), or one its own initializer reads; the first in sorted
    order, or None."""

    analysis = _analyze_names(function)
    names = sorted(analysis.hiding | analysis.self_reads)
    return names[0] if names else None


class _RenamedVariables(LLIRRewriter):
    """A copy of a function with the variables in ``spellings`` renamed where their
    names are spelled: their declarations and every use bound to them, located by
    ``sites`` (``_NameAnalysis.sites`` of the same function). Every other use of the
    same name keeps it, since it means something else where it is.

    The walk that found the sites and this rewrite give a node the same path; a site
    of a renamed variable that the rewrite does not reach, or that spells another name,
    is refused, so a renaming is applied whole or not at all."""

    def __init__(
        self,
        sites: Dict[Tuple[str, ...], _Binding],
        spellings: Dict[_Binding, str],
    ) -> None:
        super().__init__(_NAME_ANALYSIS_CONTEXT)
        self.sites = sites
        self.spellings = spellings
        self.reached: Set[Tuple[str, ...]] = set()

    def _spelling(self, name: str, path: Tuple[str, ...]) -> Optional[str]:
        binding = self.sites.get(path)
        if binding is None or binding not in self.spellings:
            return None
        if binding.name != name:
            raise CodegenError(
                f"the renaming of {binding.name!r} reached {name!r} at its site",
                code="generated_name_collision",
            )
        self.reached.add(path)
        return self.spellings[binding]

    def finish(self, rewritten: llir.Function) -> llir.Function:
        missed = sorted(
            binding.name
            for path, binding in self.sites.items()
            if binding in self.spellings and path not in self.reached
        )
        if missed:
            raise CodegenError(
                f"the renaming of {missed[0]!r} did not reach every use of it",
                code="generated_name_collision",
            )
        return rewritten

    def rewrite_var(self, node: llir.Var, path: Tuple[str, ...]) -> llir.Var:
        rewritten = super().rewrite_var(node, path)
        spelling = self._spelling(rewritten.name, path)
        if spelling is not None:
            rewritten.name = spelling
        return rewritten

    def rewrite_fixed_stack_array_decl(
        self, node: llir.FixedStackArrayDecl, path: Tuple[str, ...]
    ) -> llir.FixedStackArrayDecl:
        rewritten = super().rewrite_fixed_stack_array_decl(node, path)
        spelling = self._spelling(rewritten.name, path)
        if spelling is None:
            return rewritten
        # A frozen statement: a new one, checked as any is when it is made.
        return dataclasses.replace(rewritten, name=spelling)

    def rewrite_function_call(
        self, node: llir.FunctionCall, path: Tuple[str, ...]
    ) -> llir.FunctionCall:
        rewritten = super().rewrite_function_call(node, path)
        spelling = self._spelling(rewritten.name, path)
        if spelling is None:
            return rewritten
        return llir.FunctionCall(
            spelling, rewritten.args, rewritten.template_args, local_callable=True
        )

    def rewrite_function_call_stmt(
        self, node: llir.FunctionCallStmt, path: Tuple[str, ...]
    ) -> llir.FunctionCallStmt:
        rewritten = super().rewrite_function_call_stmt(node, path)
        spelling = self._spelling(rewritten.name, path)
        if spelling is None:
            return rewritten
        return llir.FunctionCallStmt(
            spelling,
            rewritten.args,
            rewritten.template_args,
            result_storage=rewritten.result_storage,
            local_callable=True,
        )


def _fresh_spelling(name: str, taken: Set[str], macros: FrozenSet[str]) -> str:
    """The first of ``<base>_1``, ``<base>_2``, ... that is not in ``taken``, not a
    macro and not reserved to C++ (``_reserved_to_cpp``); ``<base>`` is ``name`` with
    its runs of underscores made single and its edge underscores removed (``v`` when
    nothing is left), so that no spelling is an identifier the C++ standard reserves to
    the implementation ([lex.name]: a double underscore, or an underscore and an
    uppercase letter first). Added to ``taken``."""

    base = re.sub("_+", "_", name).strip("_") or "v"
    suffix = 1
    while True:
        spelling = f"{base}_{suffix}"
        if (
            spelling not in taken
            and spelling not in macros
            and not _reserved_to_cpp(spelling)
        ):
            taken.add(spelling)
            return spelling
        suffix += 1


class _RenamedCalls(LLIRRewriter):
    """A copy of a function with the calls at ``sites`` (paths of
    ``_NameAnalysis.outside_call_sites``) naming ``spelling``, a function outside."""

    def __init__(self, sites: Set[Tuple[str, ...]], spelling: str) -> None:
        super().__init__(_NAME_ANALYSIS_CONTEXT)
        self.sites = sites
        self.spelling = spelling
        self.reached: Set[Tuple[str, ...]] = set()

    def rewrite_function_call(
        self, node: llir.FunctionCall, path: Tuple[str, ...]
    ) -> llir.FunctionCall:
        rewritten = super().rewrite_function_call(node, path)
        if path not in self.sites:
            return rewritten
        self.reached.add(path)
        return llir.FunctionCall(
            self.spelling, rewritten.args, rewritten.template_args, local_callable=False
        )

    def rewrite_function_call_stmt(
        self, node: llir.FunctionCallStmt, path: Tuple[str, ...]
    ) -> llir.FunctionCallStmt:
        rewritten = super().rewrite_function_call_stmt(node, path)
        if path not in self.sites:
            return rewritten
        self.reached.add(path)
        return llir.FunctionCallStmt(
            self.spelling,
            rewritten.args,
            rewritten.template_args,
            result_storage=rewritten.result_storage,
            local_callable=False,
        )


def _with_own_function_name(
    function: llir.Function, analysis: _NameAnalysis, macros: FrozenSet[str]
) -> llir.Function:
    """``function``, a kernel's function (``analysis`` is its analysis), with a name no
    other word of it and no macro of ``macros`` is: its own, or else a fresh spelling,
    which its calls of itself then name too.

    Only the entry point calls the function by name (the interface table holds the
    caller's name as text), so its name is codegen's own identifier: undefined as a
    macro for the definition's length like the others (``_macro_guarded``), it must be
    spelled nowhere else in the definition with another meaning. ``pair.evaluate``,
    with a macro ``evaluate`` defined after the class, keeps the macro, and a typed call
    of ``evaluate`` that reaches no variable is the function itself.
    """

    name = function.name
    spelled = (
        analysis.declared
        | analysis.free
        | analysis.text_words
        | analysis.non_variable_words
    )
    if name not in spelled and name not in macros and not _reserved_to_cpp(name):
        return function
    spelling = _fresh_spelling(name, set(_names_of(analysis)), macros)
    sites = set(analysis.outside_call_sites.get(name, ()))
    rewriter = _RenamedCalls(sites, spelling)
    rewritten = cast(llir.Function, rewriter.rewrite(function))
    if rewriter.reached != sites:
        raise CodegenError(
            f"the renaming of function {name!r} did not reach each of its calls",
            code="generated_name_collision",
        )
    return llir.Function(
        return_type=rewritten.return_type,
        name=spelling,
        args=rewritten.args,
        body=rewritten.body,
        interface=rewritten.interface,
    )


def _renamed(
    function: llir.Function,
    analysis: _NameAnalysis,
    bindings: Sequence[_Binding],
    macros: FrozenSet[str],
) -> llir.Function:
    """``function`` with each of ``bindings`` (variables of ``analysis``, the analysis of
    ``function``) renamed to a fresh spelling, one per name, chosen in name order."""

    taken = set(_names_of(analysis))
    by_name: Dict[str, str] = {}
    for name in sorted({binding.name for binding in bindings}):
        by_name[name] = _fresh_spelling(name, taken, macros)
    rewriter = _RenamedVariables(
        analysis.sites, {binding: by_name[binding.name] for binding in bindings}
    )
    return rewriter.finish(cast(llir.Function, rewriter.rewrite(function)))


def _top_level_declarations(statements: Sequence[llir.Stmt]) -> Set[str]:
    """The names the statements of one block declare in that block itself."""

    names: Set[str] = set()
    for statement in statements:
        kind = type(statement)
        if kind in (llir.VarDecl, llir.VarInit, llir.DirectInit, llir.LambdaDef):
            names.add(getattr(statement, "var").name)
        elif kind is llir.FixedStackArrayDecl:
            names.add(cast(llir.FixedStackArrayDecl, statement).name)
        elif kind is llir.RawStmt:
            names.update(cast(llir.RawStmt, statement).declares)
    return names


def rename_apart(
    statements: List[llir.Stmt], enclosing: llir.Function, position: int
) -> Optional[List[llir.Stmt]]:
    """``statements``, to be placed in ``enclosing``'s body at top-level index
    ``position``, with the variables they declare renamed apart from the variables in
    scope there (``enclosing``'s parameters and the declarations at the top of its
    body ahead of ``position``), so that no declaration of theirs hides one of those.

    Each such variable's declaration and every use bound to it take the first of
    ``name_1``, ``name_2``, ... that neither ``statements`` nor ``enclosing`` uses; a
    use of the same name that means the enclosing variable keeps the name (a read ahead
    of the declaration, a range-based loop's range). None when such a variable's name
    is also written in text codegen copies unchanged (``_Binding.in_text``).
    """

    in_scope = {
        getattr(argument, "name", None) for argument in enclosing.args
    } | _top_level_declarations(enclosing.body[:position])
    placed = llir.Function(
        name=enclosing.name,
        args=[],
        body=list(statements),
        return_type=llir.DataType.VOID,
    )
    analysis = _analyze_names(placed)
    clash = [binding for binding in analysis.bindings if binding.name in in_scope]
    if not clash:
        return statements
    if any(binding.in_text for binding in clash):
        return None
    taken = set(generated_names(enclosing))
    taken |= _names_of(analysis)
    by_name: Dict[str, str] = {}
    for name in sorted({binding.name for binding in clash}):
        by_name[name] = _fresh_spelling(name, taken, frozenset())
    rewriter = _RenamedVariables(
        analysis.sites, {binding: by_name[binding.name] for binding in clash}
    )
    renamed = rewriter.finish(cast(llir.Function, rewriter.rewrite(placed)))
    return list(renamed.body)


def generated_name_conflicts(
    function: llir.Function,
    compile_options: Optional["CompileOptions"] = None,
) -> FrozenSet[str]:
    """The names that make ``function`` render with another meaning than lowering gave
    it, and that codegen refuses (``generated_name_collision``): each declaration that
    hides a variable already in scope, each initializer that reads the variable it
    declares, each call whose meaning C++ leaves open (``_NameAnalysis.ambiguous_calls``),
    and each variable that needs another name (``_needs_renaming``) whose name is also
    written in text codegen copies unchanged.

    Codegen renames the other variables that need it itself
    (``LLIRLowerer._with_unambiguous_names``). A compiler path that still has the
    caller's statement can lower it again with other names for the caller's indices
    and workspaces when this is not empty (``ops._compile_direct_cin``).
    """

    analysis = _analyze_names(function)
    renamed, _ = _needs_renaming(
        analysis, _kernel_macro_names(analysis, compile_options)
    )
    return frozenset(
        analysis.hiding
        | analysis.self_reads
        | analysis.ambiguous_calls
        | {binding.name for binding in renamed if binding.in_text}
    )


def _needs_renaming(
    analysis: _NameAnalysis, inventory: Optional[FrozenSet[str]]
) -> Tuple[List[_Binding], FrozenSet[str]]:
    """The variables whose name means something else in the kernel's translation unit,
    and the macros they were tested against.

    With the macro inventory of the build's compiler (``inventory``): a macro of the
    translation unit, a keyword, a predefined identifier or a type name the function
    spells (``_means_something_else``), or a function a call in the variable's scope
    names (``_Binding.hides_call``). Tested name by name: the inventory has thousands
    of names.

    Without a compiler (``inventory`` None) the macros are tested against the ones the
    package's own text defines (``_macros_defined_by_package``), and every name the
    function then declares is undefined as a macro around it
    (``LLIRLowerer.lower_llir``). A variable whose name the function also spells where
    none of its variables is meant (a read with no declaration in scope, a word of text,
    a call of a function declared outside it, a member of an object, a class or a
    namespace) is renamed as well: the preprocessor replaces a macro's name wherever it
    is a token, whatever C++ would look it up as, so that spelling may be a macro of the
    compiler's library, which the undefinition would remove. With the inventory such a
    spelling is a macro of no listed name, or the variable would be renamed for it.
    """

    macros = (
        inventory if inventory is not None else _macros_defined_by_package(analysis)
    )
    used_free = (
        analysis.free
        | analysis.free_text
        | analysis.calls
        | analysis.non_variable_words
        if inventory is None
        else frozenset()
    )
    return [
        binding
        for binding in analysis.bindings
        if binding.hides_call
        or binding.name in macros
        or binding.name in used_free
        or _means_something_else(binding.name, analysis)
    ], macros


def _names_of(analysis: _NameAnalysis) -> Set[str]:
    """Every identifier the function spells: the names it declares, reads, calls or
    writes in text codegen copies unchanged, and the members, classes and namespaces it
    names (``non_variable_words``). A fresh spelling is none of them: rendered without a
    compiler, a variable's spelling is undefined as a macro for the function's length,
    and a member of that name that a macro of the compiler's library spells (one
    defined after its class) would then lose the macro."""

    return (
        analysis.declared
        | analysis.free
        | analysis.calls
        | analysis.text_words
        | analysis.non_variable_words
    )


def generated_names(function: llir.Function) -> FrozenSet[str]:
    """Every name ``function`` declares, reads, calls or writes in text codegen copies
    unchanged, and every member, class or namespace it names (``_NameAnalysis``)."""

    return frozenset(_names_of(_analyze_names(function)))


def _kernel_macro_names(
    analysis: _NameAnalysis,
    compile_options: Optional["CompileOptions"],
) -> Optional[FrozenSet[str]]:
    """The macros defined where ``function``'s code begins in a kernel's translation
    unit (``utils.kernel_macro_names``: the build's preamble and the packaged headers
    the function's types need), under ``compile_options`` or the options of the
    environment; None when the build's compiler is missing, so that no translation unit
    can be asked (``_macros_defined_by_package`` then gives the ones known without
    one).
    """

    from ..utils import _resolve_compile_options, kernel_macro_names

    try:
        options = (
            compile_options
            if compile_options is not None
            else _resolve_compile_options(None)
        )
    except CompileOptionsError as error:
        if all(
            diagnostic.code == "compiler_not_found" for diagnostic in error.diagnostics
        ):
            return None
        raise
    return kernel_macro_names(options.build, tuple(sorted(analysis.headers)))


# A macro definition's name in C++ text.
_DEFINE = re.compile(r"^[ \t]*#[ \t]*define[ \t]+([^\W\d]\w*)", re.MULTILINE)


def _macros_defined_by_package(analysis: _NameAnalysis) -> FrozenSet[str]:
    """The macros the kernel preamble and the packaged headers ``analysis`` records
    define in their own text: those known without a compiler. The headers they include
    from the compiler's library define others, which only that compiler can list."""

    from ..utils import jit_preamble_text, packaged_header_text

    text = jit_preamble_text() + "".join(
        packaged_header_text(header) for header in sorted(analysis.headers)
    )
    return frozenset(_DEFINE.findall(text))


def _macro_guarded(definition: str, names: Sequence[str]) -> str:
    """``definition`` with each of ``names`` undefined as a macro for its length and
    restored after it (``#pragma push_macro`` / ``pop_macro``, which GCC, Clang and
    MSVC accept for a name that is no macro too)."""

    opening = "".join(
        f'#pragma push_macro("{name}")\n#undef {name}\n' for name in names
    )
    closing = "".join(f'\n#pragma pop_macro("{name}")' for name in reversed(names))
    return opening + definition + closing


# The comment line that opens a kernel library's interface table, after its function:
# everything before it is the kernel's code, everything after it what scorch_ops reads.
KERNEL_INTERFACE_HEADING = "// The kernel's interface (csrc/kernel_abi.h)."
# The identifiers of the package's headers (csrc/kernel_abi.h, csrc/kernel_runtime.h)
# that a kernel's interface table and entry point spell, besides the element type tags
# (_KERNEL_DTYPE_NAMES): the two symbols scorch_ops looks up by name, whose spelling is
# fixed, and the types, the namespace and the template they name. A tuning header the
# build includes, which kernel_runtime.h's declarations follow, or code after the
# headers may define a macro of any of these names, which would replace it where it is
# spelled. kernel_runtime.h undefines each from the tuning header to its end, so its
# declarations have these names; the interface undefines each for its own length, and
# the function's declarator its name and its parameter's type, so their uses have them
# too (_kernel_interface_text, _with_fixed_declarator). The headers' own macros
# (SCORCH_KERNEL_ABI_VERSION, SCORCH_KERNEL_EXPORT, SCORCH_KERNEL_BODY) are meant to be
# macros and stay.
KERNEL_INTERFACE_NAMES = (
    "ScorchKernelCall",
    "ScorchKernelInterface",
    "ScorchKernelTensorInterface",
    "run",
    "scorch_kernel",
    "scorch_kernel_interface",
    "scorch_kernel_run",
)


def _marked(name: str) -> str:
    """``name`` as an identifier codegen writes itself, spelled once its text is complete
    (``_spell_temporaries``)."""

    return _TEMPORARY_MARK + name + _TEMPORARY_MARK


def _kernel_interface_text(
    function: str,
    interface: llir.KernelInterface,
    macros: FrozenSet[str],
) -> str:
    """The interface table and the entry point a generated kernel library exports after
    its function ``function`` (csrc/kernel_abi.h): the two symbols scorch_ops looks up.

    The arrays are in an unnamed namespace, so nothing but the two symbols leaves the
    library; an empty array is a null pointer with a count of 0. The arrays and the
    entry point's parameter are identifiers codegen writes itself: each is spelled
    ``scorch_interface_...`` (or ``call``), or past a macro of ``macros`` (the
    translation unit's, as for the function's own identifiers) the first of
    ``<name>_1``, ``<name>_2``, ... that no macro and no other word of the text is
    (``_spell_temporaries``). Every identifier the text spells but the headers' own
    macros, the C++ keywords and the integer types is undefined as a macro for its
    length (``_macro_guarded``): the names the package's headers fix
    (``KERNEL_INTERFACE_NAMES``, the element type tags), ``function``, and the
    identifiers codegen writes here. The text holds nothing else, so no macro changes
    what it means, whether or not the translation unit's macros are known, and wherever
    the kernel is compiled.
    """

    definitions: List[str] = []

    def array(name: str, element: str, values: Sequence[str]) -> str:
        if not values:
            return "nullptr"
        name = _marked(name)
        definitions.append(f"const {element} {name}[] = {{{', '.join(values)}}};")
        return name

    def ints(name: str, element: str, values: Tuple[int, ...]) -> str:
        return array(name, element, [str(value) for value in values])

    def strings(name: str, values: Sequence[str]) -> str:
        return array(name, "char* const", list(values))

    if type(interface.inputs) is not tuple or any(
        type(tensor) is not llir.KernelTensorInterface for tensor in interface.inputs
    ):
        raise CodegenError(
            "kernel interface inputs must be a tuple of KernelTensorInterface",
            code="invalid_llir_value",
        )
    level_types = _interface_ints(interface.result_level_types, "result level types")
    level_kinds = _interface_ints(interface.result_level_kinds, "result level kinds")
    result_shape = _interface_ints(interface.result_shape, "result shape")
    if len(level_kinds) != len(level_types) or (
        result_shape and len(result_shape) != len(level_types)
    ):
        raise CodegenError(
            "kernel interface result levels and shape disagree in rank",
            code="invalid_llir_value",
        )
    entries = []
    for position, tensor in enumerate(interface.inputs):
        kinds = _interface_ints(tensor.level_kinds, "input level kinds")
        order = _interface_ints(tensor.mode_order, "input mode order")
        shape = _interface_ints(tensor.shape, "input shape")
        if len(order) != len(kinds) or (shape and len(shape) != len(kinds)):
            raise CodegenError(
                "kernel interface input levels, mode order and shape disagree in rank",
                code="invalid_llir_value",
            )
        entries.append(
            "{"
            + ", ".join(
                (
                    _interface_identifier(tensor.name, "input name"),
                    _interface_dtype(tensor.dtype, "input dtype"),
                    str(len(kinds)),
                    ints(
                        f"scorch_interface_input{position}_level_kinds",
                        "int32_t",
                        kinds,
                    ),
                    ints(
                        f"scorch_interface_input{position}_mode_order", "int32_t", order
                    ),
                    str(len(shape)),
                    ints(f"scorch_interface_input{position}_shape", "int64_t", shape),
                )
            )
            + "}"
        )
    extra_names = tuple(
        _interface_identifier(name, "post-op tensor name")
        for name in interface.extra_names
    )
    extra_dtype = (
        _interface_dtype(interface.extra_dtype, "post-op tensor dtype")
        if extra_names
        else "0"
    )
    result_dtype = _interface_dtype(interface.result_dtype, "result dtype")
    bindings = _interface_ints(interface.extent_bindings, "index-extent bindings")
    if len(bindings) % 3:
        raise CodegenError(
            "kernel interface index-extent bindings must be triples",
            code="invalid_llir_value",
        )
    argument_names = tuple(
        _interface_identifier(name, "index-extent argument name")
        for name in interface.extent_argument_names
    )
    index_names = tuple(
        _interface_identifier(name, "index-extent index name")
        for name in interface.extent_index_names
    )
    fields = (
        "SCORCH_KERNEL_ABI_VERSION",
        _interface_identifier(interface.function_name, "function name"),
        result_dtype,
        str(len(level_types)),
        ints("scorch_interface_result_level_types", "int32_t", level_types),
        ints("scorch_interface_result_level_kinds", "int32_t", level_kinds),
        str(len(result_shape)),
        ints("scorch_interface_result_shape", "int64_t", result_shape),
        str(len(entries)),
        array("scorch_interface_inputs", "ScorchKernelTensorInterface", entries),
        str(len(extra_names)),
        strings("scorch_interface_extra_names", extra_names),
        extra_dtype,
        str(len(argument_names)),
        strings("scorch_interface_extent_argument_names", argument_names),
        str(len(index_names)),
        strings("scorch_interface_extent_index_names", index_names),
        str(len(bindings)),
        ints("scorch_interface_extent_bindings", "int32_t", bindings),
    )
    lines = []
    if definitions:
        lines.extend(["namespace {", *definitions, "}  // namespace"])
    lines.append(
        "SCORCH_KERNEL_EXPORT const ScorchKernelInterface scorch_kernel_interface = {"
    )
    lines.extend(f"    {field}," for field in fields)
    call = _marked("call")
    lines.extend(
        [
            "};",
            "SCORCH_KERNEL_EXPORT int32_t scorch_kernel_run("
            f"const ScorchKernelCall* {call}) noexcept {{",
            f"  return scorch_kernel::run<&{function}>({call});",
            "}",
        ]
    )
    text, own = _spell_temporaries("\n".join(lines), macros)
    # The element type tags the text spells: its inputs', its result's and its post-op
    # tensors'.
    tags = {tensor.dtype for tensor in interface.inputs}
    tags.add(result_dtype)
    if extra_names:
        tags.add(extra_dtype)
    guarded = {function, *KERNEL_INTERFACE_NAMES, *tags, *own}
    text = _macro_guarded(text, tuple(sorted(guarded)))
    return KERNEL_INTERFACE_HEADING + "\n" + text + "\n"


def _with_fixed_declarator(definition: str, names: Sequence[str]) -> str:
    """``definition``, a function definition whose first line is its declarator and an
    opening brace, with each of ``names`` undefined as a macro for the declarator alone
    and restored before the brace.

    The function's name and its parameter's type are the package's (the entry point
    names the function, KERNEL_INTERFACE_NAMES), so a macro of either name must not
    replace them; but the body may spell the same name with another meaning (a member
    ``pair.evaluate`` that a macro ``evaluate`` makes ``pair.primary``), which the
    macro must keep.
    """

    newline = definition.find("\n")
    declarator = definition if newline < 0 else definition[:newline]
    rest = "" if newline < 0 else definition[newline:]
    if not declarator.endswith("{"):
        raise CodegenError(
            "a function definition's first line must end with its opening brace",
            code="invalid_llir_value",
        )
    indent = declarator[: len(declarator) - len(declarator.lstrip())]
    opening = "".join(
        f'#pragma push_macro("{name}")\n#undef {name}\n' for name in names
    )
    closing = "".join(f'#pragma pop_macro("{name}")\n' for name in reversed(names))
    return opening + declarator[:-1].rstrip() + "\n" + closing + indent + "{" + rest


class LLIRLowerer:
    """
    This is a class to lower LLIR to C++ code (string).
    """

    indent_str = "  "
    indent_level = 0
    no_comments = False

    # Higher values bind more tightly.  The table intentionally contains only
    # operators represented by the current LLIR; accepting arbitrary spelling
    # here would let malformed IR bypass the codegen boundary.
    _BINARY_PRECEDENCE = {
        "||": 1,
        "&&": 2,
        "|": 3,
        "^": 4,
        "&": 5,
        "==": 6,
        "!=": 6,
        "<": 7,
        "<=": 7,
        ">": 7,
        ">=": 7,
        "<<": 8,
        ">>": 8,
        "+": 9,
        "-": 9,
        "*": 10,
        "/": 10,
        "%": 10,
    }
    _CONDITIONAL_PRECEDENCE = 0
    _UNARY_PRECEDENCE = 11
    _POSTFIX_PRECEDENCE = 12
    _PRIMARY_PRECEDENCE = 13
    _UNARY_OPERATORS = {"+", "-", "!", "~", "*", "&", "++", "--"}
    _MAX_CODEGEN_TREE_DEPTH = 256

    def __init__(self, compile_options: Optional["CompileOptions"] = None) -> None:
        """Bind code emission to the compilation's immutable options snapshot.

        Standalone LLIR rendering remains available without constructing compiler
        options. Production compilation paths pass the snapshot explicitly.
        """

        if compile_options is not None:
            from .compile_options import CompileOptions

            if type(compile_options) is not CompileOptions:
                raise ScorchTypeError(
                    "compile_options must be a CompileOptions instance",
                    code="internal_argument_type_invalid",
                )
        self.compile_options = compile_options
        self.no_comments = (
            not compile_options.emit_comments if compile_options is not None else False
        )
        self._emission_depth = 0
        # How a kernel's parameter (llir.KERNEL_CALL) is rendered: the sentinel while a
        # kernel's function is rendered (lower_function_definition), else its usual
        # identifier, so a statement rendered on its own reads as the kernel holds it.
        self._kernel_call_spelling = KERNEL_CALL_IDENTIFIER
        # The packaged headers the types rendered so far need, in first-use order
        # (``_type_text``); ``lower_function_definition`` places them ahead of a
        # function.
        self._packaged_headers: List[str] = []
        # How many function definitions are being rendered: inside one, codegen's own
        # identifiers are marked and spelled once the function is complete (_temporary).
        self._function_depth = 0
        # The lines of the packaged headers placed in the text the innermost rendering
        # that has returned gave, counted from 1 in that text: set by a function
        # definition, shifted by the statement sequence that joins it with others.
        self._header_lines: PackagedHeaderLines = ()
        # The same for the text the last outermost rendering returned
        # (``lower_llir`` or ``lower_function_definition`` called from outside).
        self.packaged_header_lines: PackagedHeaderLines = ()
        # How many packaged headers this lowerer has placed, to tell which renderings
        # placed one.
        self._headers_placed = 0

    def _temporary(self, name: str) -> str:
        """An identifier codegen introduces itself, outside every LLIR declaration: marked
        inside a function, to be spelled when the function is complete
        (``_spell_temporaries``), else written as ``name``."""

        if self._function_depth:
            return f"{_TEMPORARY_MARK}{name}{_TEMPORARY_MARK}"
        return name

    def _type_text(self, data_type: llir.DataType) -> str:
        """The C++ spelling of ``data_type``, recording the packaged header that
        defines it when the JIT preamble does not (``llir.DataType.packaged_header``).

        Every type the emitted code names is rendered here, so a function's source
        carries exactly the headers of the types it names.
        """
        if type(data_type) is llir.DataType:
            name = data_type.packaged_header()
            if name is not None and name not in self._packaged_headers:
                self._packaged_headers.append(name)
        return data_type.value

    def _lower_typed_var(self, var: llir.Var) -> str:
        if type(var) is not llir.Var:
            raise CodegenError(
                "typed variable emission requires an exact LLIR Var; got "
                f"{type(var).__name__}",
                code="unknown_llir_node",
            )
        qualifier = "__restrict__ " if var.is_restrict else ""
        return f"{self._type_text(var.type)} {qualifier}{self._var_text(var)}"

    def _var_text(self, var: llir.Var) -> str:
        """A variable's name in C++: its own, or for a kernel's parameter
        (``llir.KERNEL_CALL``) the spelling of the function being rendered."""

        is_call_name = var.name == llir.KERNEL_CALL
        is_call_type = var.type is llir.DataType.CONST_PTR_SCORCH_KERNEL_CALL
        if is_call_name != is_call_type:
            raise CodegenError(
                f"only the kernel's parameter is named {llir.KERNEL_CALL!r} and has type "
                f"{llir.DataType.CONST_PTR_SCORCH_KERNEL_CALL.value!r}; got "
                f"{var.name!r} of type {var.type!r}",
                code="invalid_llir_value",
            )
        return self._kernel_call_spelling if is_call_name else var.name

    def _render_call_template_args(self, value: object, *, owner: str) -> str:
        """Render one explicit ``<...>`` call template-argument list."""

        if type(value) is not tuple or any(
            type(argument) is not llir.DataType for argument in value
        ):
            raise CodegenError(
                f"{owner}.template_args must be a tuple of DataType values",
                code="invalid_call_template_args",
            )
        if not value:
            return ""
        return "<" + ", ".join(self._type_text(argument) for argument in value) + ">"

    @staticmethod
    def _validate_expression_sequence(value: object, field: str) -> None:
        if type(value) is not list and type(value) is not tuple:
            raise CodegenError(
                f"{field} must be an exact list or tuple",
                code="invalid_expression_sequence",
            )
        for expression in value:
            if type(expression) not in EMITTED_LLIR_EXPRESSION_NODE_TYPES:
                raise CodegenError(
                    f"{field} must contain exact LLIR expressions; got "
                    f"{type(expression).__name__}",
                    code="invalid_expression_sequence",
                )

    @staticmethod
    def _validated_address_of_operand(address: llir.AddressOf) -> llir.AssignmentTarget:
        operand = getattr(address, "operand", None)
        try:
            llir._validate_address_of_operand(operand)
        except TypeError as error:
            raise CodegenError(str(error), code="invalid_address_of_operand") from error
        return cast(llir.AssignmentTarget, operand)

    @classmethod
    def _validate_statement_sequence(cls, value: object, field: str) -> None:
        if type(value) is not list and type(value) is not tuple:
            raise CodegenError(
                f"{field} must be an exact list or tuple",
                code="invalid_statement_sequence",
            )
        for statement in value:
            if type(statement) is list or type(statement) is tuple:
                cls._validate_statement_sequence(statement, field)
            elif type(statement) not in EMITTED_LLIR_STATEMENT_NODE_TYPES:
                raise CodegenError(
                    f"{field} must contain exact LLIR statements; got "
                    f"{type(statement).__name__}",
                    code="invalid_statement_sequence",
                )

    @classmethod
    def _validate_exact_codegen_tree(
        cls,
        value: object,
        path: str = "root",
        active: Optional[set[int]] = None,
    ) -> None:
        """Reject unknown node/container subclasses anywhere in one emission tree.

        This is a cheap type-boundary scan, not the full LLIR verifier. It runs
        once per public emission call so branch-selective formatting cannot hide
        an unknown child while recursive formatting remains linear.
        """

        if type(value) is str:
            return
        if isinstance(value, str):
            raise CodegenError(
                f"{path} must not contain a string subclass; got {type(value).__name__}",
                code="invalid_llir_value",
            )
        if isinstance(value, llir.Node):
            if type(value) not in EMITTED_LLIR_NODE_TYPES:
                raise CodegenError(
                    "No C++ codegen implemented for LLIR node type: "
                    f"{type(value).__name__} at {path}",
                    code="invalid_llir_value",
                )
            if active is None:
                active = set()
            value_id = id(value)
            if value_id in active:
                raise CodegenError(f"{path} must be acyclic", code="invalid_llir_value")
            if len(active) >= cls._MAX_CODEGEN_TREE_DEPTH:
                raise CodegenError(
                    f"{path} exceeds the maximum supported nesting depth",
                    code="invalid_llir_value",
                )
            active.add(value_id)
            try:
                for field, child in vars(value).items():
                    cls._validate_exact_codegen_tree(
                        child,
                        f"{path}.{field}",
                        active,
                    )
            finally:
                active.remove(value_id)
            return
        if type(value) is list or type(value) is tuple:
            if active is None:
                active = set()
            value_id = id(value)
            if value_id in active:
                raise CodegenError(f"{path} must be acyclic", code="invalid_llir_value")
            if len(active) >= cls._MAX_CODEGEN_TREE_DEPTH:
                raise CodegenError(
                    f"{path} exceeds the maximum supported nesting depth",
                    code="invalid_llir_value",
                )
            active.add(value_id)
            try:
                for index, child in enumerate(value):
                    cls._validate_exact_codegen_tree(
                        child,
                        f"{path}[{index}]",
                        active,
                    )
            finally:
                active.remove(value_id)
            return
        if isinstance(value, (list, tuple)):
            raise CodegenError(
                f"{path} must not contain a list/tuple subclass; got "
                f"{type(value).__name__}",
                code="invalid_llir_value",
            )

    def _validate_direct_entry(self, value: object) -> None:
        if self._emission_depth == 0:
            self._validate_exact_codegen_tree(value)

    def lower_llir(
        self,
        ir: LLIREmissionValue,
        indent_level: int = 0,
        no_semicolon: bool = False,
        no_comments: bool = False,
    ) -> str:
        self._validate_direct_entry(ir)
        self._emission_depth += 1
        try:
            placed_before = self._headers_placed
            self._header_lines = ()
            text = self._lower_llir_impl(
                ir,
                indent_level=indent_level,
                no_semicolon=no_semicolon,
                no_comments=no_comments,
            )
            # A function definition places its packaged headers at the start of its own
            # text (``lower_function_definition``), and a statement sequence counts the
            # lines ahead of each of its parts; any other construct holding a function
            # would put text ahead of the headers that nothing counts.
            if type(ir) not in (llir.Function, list, tuple):
                if self._headers_placed != placed_before:
                    raise CodegenError(
                        "a function that needs a packaged header is defined inside "
                        f"{type(ir).__name__}: a function definition belongs in a "
                        "statement sequence",
                        code="invalid_llir_value",
                    )
                self._header_lines = ()
        finally:
            self._emission_depth -= 1
        if self._emission_depth == 0:
            self.packaged_header_lines = self._header_lines
        return text

    def lower_generated_source(self, ir: LLIREmissionValue) -> GeneratedSource:
        """Render ``ir``, a kernel's code, with the lines of each packaged header placed
        in it (``GeneratedSource``)."""

        text = self.lower_llir(ir)
        return GeneratedSource(text, self.packaged_header_lines)

    def _lower_llir_impl(
        self,
        ir: LLIREmissionValue,
        indent_level: int = 0,
        no_semicolon: bool = False,
        no_comments: bool = False,
    ) -> str:
        if no_comments:
            if self.compile_options is not None and self.compile_options.emit_comments:
                from .diagnostics import (
                    CompileOptionsDiagnostic,
                    CompileOptionsError,
                )

                raise CompileOptionsError(
                    (
                        CompileOptionsDiagnostic(
                            code="conflicting_emission_policy",
                            field="no_comments",
                            message=(
                                "an explicit CompileOptions snapshot requires "
                                "comment emission"
                            ),
                        ),
                    )
                )
            self.no_comments = True

        if type(ir) is str:
            return indent_level * self.indent_str + ir

        elif type(ir) is list or type(ir) is tuple:
            self._validate_statement_sequence(ir, "LLIR statement sequences")
            parts: List[str] = []
            part_header_lines: List[Tuple[str, int, int]] = []
            for node in ir:
                part = self.lower_llir(node, indent_level)
                if part == "":
                    continue
                if self._header_lines:
                    # The parts are joined with one newline each: this one starts after
                    # the lines of those before it.
                    before = sum(earlier.count("\n") + 1 for earlier in parts)
                    part_header_lines.extend(
                        (name, before + first, before + last)
                        for name, first, last in self._header_lines
                    )
                parts.append(part)
            self._header_lines = tuple(part_header_lines)
            return "\n".join(parts)

        elif type(ir) is llir.Comment:
            if self.no_comments:
                return ""
            return self.lower_llir(f"// {ir.value}", indent_level)

        elif type(ir) is llir.BlankLine:
            return self.lower_llir(" ", indent_level)

        elif type(ir) is llir.FixedStackArrayDecl:
            declaration = cast(llir.FixedStackArrayDecl, ir)
            try:
                LLIRWalker(_FIXED_STACK_ARRAY_CODEGEN_CONTEXT).walk(declaration)
            except LLIRTraversalError as error:
                raise CodegenError(
                    f"Invalid LLIR fixed stack array declaration: {error}",
                    code="invalid_fixed_stack_array_declaration",
                ) from error
            return self.lower_llir(
                f"{self._type_text(declaration.element_type)} {declaration.name}"
                f"[{self._render_expression(declaration.extent)}] = "
                f"{self._render_expression(declaration.initializer)};",
                indent_level,
            )

        elif type(ir) is llir.VarInit:
            return self.lower_llir(
                f"{self._lower_typed_var(ir.var)} {ir.op} "
                f"{self._render_expression(ir.value)};",
                indent_level,
            )

        elif type(ir) is llir.DirectInit:
            direct_initialization = cast(llir.DirectInit, ir)
            try:
                LLIRWalker(_DIRECT_INIT_CODEGEN_CONTEXT).walk(direct_initialization)
            except LLIRTraversalError as error:
                raise CodegenError(
                    f"Invalid LLIR direct initialization: {error}",
                    code="invalid_fixed_stack_array_declaration",
                ) from error
            return self.lower_llir(
                f"{self._lower_typed_var(direct_initialization.var)}("
                f"{', '.join(self._render_expression(arg) for arg in direct_initialization.args)});",
                indent_level,
            )

        elif type(ir) is llir.Assign:
            assignment = cast(llir.Assign, ir)
            try:
                LLIRWalker(_ASSIGNMENT_CODEGEN_CONTEXT).walk(assignment.var)
                llir._validate_assignment_target(assignment.var)
            except (TypeError, LLIRTraversalError) as error:
                raise CodegenError(
                    f"Invalid LLIR assignment target: {error}",
                    code="invalid_fixed_stack_array_declaration",
                ) from error
            if type(assignment.op) is not llir.AssignOp:
                raise CodegenError(
                    "LLIR Assign.op must be an AssignOp",
                    code="invalid_fixed_stack_array_declaration",
                )
            if type(assignment.cast) is not bool:
                raise CodegenError(
                    "LLIR Assign.cast must be a bool",
                    code="invalid_fixed_stack_array_declaration",
                )
            if assignment.cast and type(assignment.var) is not llir.Var:
                raise CodegenError(
                    "LLIR Assign.cast requires an exact Var target",
                    code="invalid_fixed_stack_array_declaration",
                )
            if not isinstance(assignment.value, llir.Expr):
                raise CodegenError(
                    "LLIR Assign.value must be an expression",
                    code="invalid_fixed_stack_array_declaration",
                )
            target = self._render_expression(assignment.var)
            if no_semicolon:
                return self.lower_llir(
                    f"{target} {assignment.op.value} "
                    f"{self._render_expression(assignment.value)}",
                    indent_level,
                )
            return self.lower_llir(
                f"{target} {assignment.op.value} "
                f"{self._render_expression(assignment.value)};",
                indent_level,
            )

        elif type(ir) in EMITTED_LLIR_EXPRESSION_NODE_TYPES:
            return self.lower_expression(cast(llir.Expr, ir), indent_level)

        elif type(ir) is llir.FunctionCallStmt:
            call_template_args = self._render_call_template_args(
                getattr(ir, "template_args", None),
                owner="FunctionCallStmt",
            )
            self._validate_expression_sequence(
                ir.args,
                "LLIR FunctionCallStmt.args",
            )
            return self.lower_llir(
                f"{ir.name}{call_template_args}"
                f"({', '.join(self._render_expression(arg) for arg in ir.args)});",
                indent_level,
            )

        elif type(ir) is llir.MemberCallStmt:
            return self._lower_member_call_stmt(
                cast(llir.MemberCallStmt, ir),
                indent_level,
            )

        elif type(ir) is llir.GuardedCallStmt:
            return self._lower_guarded_call_stmt(
                cast(llir.GuardedCallStmt, ir),
                indent_level,
            )

        elif type(ir) in (llir.WhileLoop, llir.ForLoop, llir.ForLoopAuto):
            return self.lower_loop_construct(
                cast(Union[llir.WhileLoop, llir.ForLoop, llir.ForLoopAuto], ir),
                indent_level,
            )

        elif type(ir) is llir.LambdaDef:
            return self.lower_lambda_def(cast(llir.LambdaDef, ir), indent_level)

        elif type(ir) is llir.IfThenElse:
            return self.lower_conditional(ir, indent_level)

        elif type(ir) is llir.VarDecl:
            return self.lower_llir(f"{self._lower_typed_var(ir.var)};", indent_level)

        elif type(ir) is llir.RawStmt:
            suffix = ";" if ir.add_semicolon else ""
            # Verbatim but for the parameter, which the text marks with a character no
            # C++ text holds (llir.RAW_KERNEL_CALL): no name or quoted text is searched for.
            code = ir.code.replace(llir.RAW_KERNEL_CALL, self._kernel_call_spelling)
            return self.lower_llir(f"{code}{suffix}", indent_level)

        elif type(ir) is llir.Break:
            return self.lower_llir("break;", indent_level)

        elif type(ir) is llir.Continue:
            return self.lower_llir("continue;", indent_level)

        elif type(ir) is llir.Increment:
            increment = cast(llir.Increment, ir)
            if type(increment.var) is not llir.Var:
                raise CodegenError(
                    "Increment.var must be an exact LLIR Var",
                    code="invalid_fixed_stack_array_declaration",
                )
            if no_semicolon:
                return self.lower_llir(f"{increment.var.name}++", indent_level)
            return self.lower_llir(f"{increment.var.name}++;", indent_level)

        elif type(ir) is llir.Function:
            return self.lower_function_definition(ir, indent_level)

        elif type(ir) is llir.Return:
            if ir.value is None:
                return self.lower_llir("return;", indent_level)
            return self.lower_llir(
                f"return {self._render_expression(ir.value)};", indent_level
            )

        raise CodegenError(
            f"No C++ codegen implemented for LLIR node type: {type(ir).__name__}",
            code="invalid_fixed_stack_array_declaration",
        )

    def _lower_member_call_stmt(
        self,
        member_call_stmt: llir.MemberCallStmt,
        indent_level: int,
    ) -> str:
        base = getattr(member_call_stmt, "base", None)
        if not isinstance(base, llir.Expr):
            raise CodegenError(
                "MemberCallStmt.base must be an LLIR Expr",
                code="invalid_member_call_stmt_base",
            )
        member = getattr(member_call_stmt, "member", None)
        if type(member) is not str or not member.isidentifier():
            raise CodegenError(
                "MemberCallStmt.member must be a non-empty identifier",
                code="invalid_member_call_stmt_member",
            )
        template_args = getattr(member_call_stmt, "template_args", None)
        if type(template_args) is not tuple or any(
            type(argument) is not llir.DataType for argument in template_args
        ):
            raise CodegenError(
                "MemberCallStmt.template_args must be a tuple of DataType values",
                code="invalid_member_call_stmt_template_args",
            )
        args = getattr(member_call_stmt, "args", None)
        if type(args) is not tuple or any(
            not isinstance(argument, llir.Expr) for argument in args
        ):
            raise CodegenError(
                "MemberCallStmt.args must be a tuple of LLIR expressions",
                code="invalid_member_call_stmt_args",
            )
        receiver = self._render_operand(
            base,
            parent_precedence=self._POSTFIX_PRECEDENCE,
            is_right_child=False,
        )
        member_template_args = (
            "<" + ", ".join(argument.value for argument in template_args) + ">"
            if template_args
            else ""
        )
        member_args = ", ".join(self._render_expression(argument) for argument in args)
        return self.lower_llir(
            f"{receiver}.{member}{member_template_args}({member_args});",
            indent_level,
        )

    def _lower_guarded_call_stmt(
        self,
        guarded_call: llir.GuardedCallStmt,
        indent_level: int,
    ) -> str:
        """Emit one single-line unbraced guarded call, ``if (cond) call;``."""

        try:
            llir._validate_guarded_call_fields(guarded_call)
        except TypeError as error:
            raise CodegenError(str(error), code="invalid_guarded_call_stmt") from error
        condition = self._render_expression(guarded_call.cond)
        call_statement = self._lower_llir_impl(guarded_call.call)
        return self.lower_llir(
            f"if ({condition}) {call_statement}",
            indent_level,
        )

    def lower_expression(
        self,
        ir: llir.Expr,
        indent_level: int = 0,
    ) -> str:
        self._validate_direct_entry(ir)
        return self.lower_llir(self._render_expression(ir), indent_level)

    def _render_expression(self, ir: llir.Expr) -> str:
        """Render an expression while preserving the LLIR expression tree.

        Parentheses are emitted only when C++ would otherwise parse a different
        tree.  In particular, a right child at the same precedence must remain
        parenthesized because all currently supported binary operators are
        left-associative and floating-point reassociation is not semantics
        preserving.
        """
        if type(ir) is llir.Literal:
            return self._render_literal(ir)

        if type(ir) is llir.QualifiedName:
            if type(ir.namespace) is not str or not ir.namespace.isidentifier():
                raise CodegenError(
                    "QualifiedName.namespace must be a non-empty identifier",
                    code="invalid_qualified_name_namespace",
                )
            if type(ir.name) is not str or not ir.name.isidentifier():
                raise CodegenError(
                    "QualifiedName.name must be a non-empty identifier",
                    code="invalid_qualified_name_name",
                )
            if type(ir.data_type) is not llir.DataType:
                raise CodegenError(
                    "QualifiedName.data_type must be a DataType",
                    code="invalid_qualified_name_data_type",
                )
            return f"{ir.namespace}::{ir.name}"

        if type(ir) is llir.Var:
            return self._var_text(ir)

        if type(ir) is llir.Cast:
            if not isinstance(ir.expr, llir.Expr):
                raise CodegenError(
                    "Cast.expr must be an LLIR Expr", code="invalid_cast_expr"
                )
            if type(ir.data_type) is not llir.DataType:
                raise CodegenError(
                    "Cast.data_type must be a DataType", code="invalid_cast_data_type"
                )
            operand = self._render_operand(
                ir.expr,
                parent_precedence=self._UNARY_PRECEDENCE,
                is_right_child=True,
            )
            return f"({self._type_text(ir.data_type)}){operand}"

        if type(ir) is llir.Select:
            return self._render_select(cast(llir.Select, ir))

        if type(ir) is llir.Sizeof:
            data_type = getattr(ir, "data_type", None)
            if type(data_type) is not llir.DataType:
                raise CodegenError(
                    "Sizeof.data_type must be a DataType",
                    code="invalid_sizeof_data_type",
                )
            return f"sizeof({self._type_text(data_type)})"

        if type(ir) is llir.AddressOf:
            address_operand = self._validated_address_of_operand(ir)
            operand = self._render_operand(
                address_operand,
                parent_precedence=self._UNARY_PRECEDENCE,
                is_right_child=True,
            )
            return f"&{operand}"

        if type(ir) in (llir.BinOp, llir.Add, llir.Mul):
            binary = cast(llir.BinOp, ir)
            if type(binary.op) is not str or not binary.op:
                raise CodegenError(
                    "LLIR binary operator must be a non-empty string",
                    code="invalid_llir_value",
                )
            if type(binary) is llir.Add and binary.op != "+":
                raise CodegenError("Add.op must remain '+'", code="invalid_add_op")
            if type(binary) is llir.Mul and binary.op != "*":
                raise CodegenError("Mul.op must remain '*'", code="invalid_mul_op")
            if not isinstance(binary.left, llir.Expr):
                raise CodegenError(
                    "BinOp.left must be an LLIR Expr", code="invalid_bin_op_left"
                )
            if not isinstance(binary.right, llir.Expr):
                raise CodegenError(
                    "BinOp.right must be an LLIR Expr", code="invalid_bin_op_right"
                )
            precedence = self._binary_precedence(binary.op)
            left = self._render_operand(
                binary.left,
                parent_precedence=precedence,
                is_right_child=False,
            )
            right = self._render_operand(
                binary.right,
                parent_precedence=precedence,
                is_right_child=True,
            )
            return f"{left} {binary.op} {right}"

        if type(ir) is llir.UnaryOp:
            if ir.op not in self._UNARY_OPERATORS:
                raise CodegenError(
                    f"Unsupported LLIR unary operator: {ir.op!r}",
                    code="invalid_llir_value",
                )
            operand = self._render_operand(
                ir.operand,
                parent_precedence=self._UNARY_PRECEDENCE,
                is_right_child=True,
            )
            return f"{ir.op} {operand}"

        if type(ir) is llir.FunctionCall:
            if type(ir.name) is not str or not ir.name.strip():
                raise CodegenError(
                    "FunctionCall.name must be a non-empty string",
                    code="invalid_function_call_name",
                )
            template_args = self._render_call_template_args(
                getattr(ir, "template_args", None), owner="FunctionCall"
            )
            if type(ir.args) is not tuple:
                raise CodegenError(
                    "FunctionCall.args must be a tuple",
                    code="invalid_function_call_args",
                )
            if any(not isinstance(argument, llir.Expr) for argument in ir.args):
                raise CodegenError(
                    "FunctionCall.args must contain only LLIR expressions",
                    code="invalid_function_call_args",
                )
            return (
                f"{ir.name}{template_args}"
                f"({', '.join(self._render_expression(arg) for arg in ir.args)})"
            )

        if type(ir) is llir.Array:
            if type(ir.values) is not tuple:
                raise CodegenError(
                    "Array.values must be a tuple", code="invalid_array_values"
                )
            if any(not isinstance(value, llir.Expr) for value in ir.values):
                raise CodegenError(
                    "Array.values must contain only LLIR expressions",
                    code="invalid_array_values",
                )
            if type(ir.data_type) is not llir.DataType:
                raise CodegenError(
                    "Array.data_type must be a DataType", code="invalid_array_data_type"
                )
            return "{" + ", ".join(self._render_expression(v) for v in ir.values) + "}"

        if type(ir) is llir.MemberAccess:
            if not isinstance(ir.base, llir.Expr):
                raise CodegenError(
                    "MemberAccess.base must be an LLIR Expr",
                    code="invalid_member_access_base",
                )
            if type(ir.member) is not str or not ir.member.isidentifier():
                raise CodegenError(
                    "MemberAccess.member must be a non-empty identifier",
                    code="invalid_member_access_member",
                )
            base = self._render_operand(
                ir.base,
                parent_precedence=self._POSTFIX_PRECEDENCE,
                is_right_child=False,
            )
            return f"{base}.{ir.member}"

        if type(ir) is llir.MemberCall:
            if not isinstance(ir.base, llir.Expr):
                raise CodegenError(
                    "MemberCall.base must be an LLIR Expr",
                    code="invalid_member_call_base",
                )
            if type(ir.member) is not str or not ir.member.isidentifier():
                raise CodegenError(
                    "MemberCall.member must be a non-empty identifier",
                    code="invalid_member_call_member",
                )
            if type(ir.template_args) is not tuple or any(
                type(argument) is not llir.DataType for argument in ir.template_args
            ):
                raise CodegenError(
                    "MemberCall.template_args must be a tuple of DataType values",
                    code="invalid_member_call_template_args",
                )
            if type(ir.args) is not tuple or any(
                not isinstance(argument, llir.Expr) for argument in ir.args
            ):
                raise CodegenError(
                    "MemberCall.args must be a tuple of LLIR expressions",
                    code="invalid_member_call_args",
                )
            base = self._render_operand(
                ir.base,
                parent_precedence=self._POSTFIX_PRECEDENCE,
                is_right_child=False,
            )
            template_args = (
                "<" + ", ".join(argument.value for argument in ir.template_args) + ">"
                if ir.template_args
                else ""
            )
            args = ", ".join(self._render_expression(argument) for argument in ir.args)
            return f"{base}.{ir.member}{template_args}({args})"

        if type(ir) is llir.ArrayAccess:
            array = self._render_operand(
                ir.array,
                parent_precedence=self._POSTFIX_PRECEDENCE,
                is_right_child=False,
            )
            return f"{array}[{self._render_expression(ir.index)}]"

        raise CodegenError(
            f"No C++ codegen implemented for LLIR expression type: {type(ir).__name__}",
            code="invalid_llir_value",
        )

    def _render_select(self, ir: llir.Select) -> str:
        """Render one conditional selection with minimal parenthesization.

        The condition must be a logical-or-expression, so a nested Select
        there needs parentheses.  Both selected operands are full expressions
        in the C++ grammar and right-nesting is the natural associativity, so
        neither requires them.
        """
        condition_value = getattr(ir, "cond", None)
        true_value = getattr(ir, "when_true", None)
        false_value = getattr(ir, "when_false", None)
        if not isinstance(condition_value, llir.Expr):
            raise CodegenError(
                "Select.cond must be an LLIR Expr", code="invalid_select_cond"
            )
        if not isinstance(true_value, llir.Expr):
            raise CodegenError(
                "Select.when_true must be an LLIR Expr", code="invalid_select_when_true"
            )
        if not isinstance(false_value, llir.Expr):
            raise CodegenError(
                "Select.when_false must be an LLIR Expr",
                code="invalid_select_when_false",
            )
        condition = self._render_operand(
            condition_value,
            parent_precedence=self._CONDITIONAL_PRECEDENCE + 1,
            is_right_child=False,
        )
        when_true = self._render_operand(
            true_value,
            parent_precedence=self._CONDITIONAL_PRECEDENCE,
            is_right_child=False,
        )
        when_false = self._render_operand(
            false_value,
            parent_precedence=self._CONDITIONAL_PRECEDENCE,
            is_right_child=True,
        )
        return f"{condition} ? {when_true} : {when_false}"

    def _render_literal(self, ir: llir.Literal) -> str:
        if type(ir.value) not in (bool, int, float, str):
            raise CodegenError(
                "Literal.value must be a bool, int, float, or string",
                code="invalid_literal_value",
            )
        if type(ir.data_type) is not llir.DataType:
            raise CodegenError(
                "Literal.data_type must be a DataType", code="invalid_literal_value"
            )
        if type(ir.value) is str and ir.data_type is llir.DataType.STRING:
            return self._render_string_literal(ir.value)
        if type(ir.value) is bool and ir.data_type is llir.DataType.BOOL:
            return "true" if ir.value else "false"
        return str(ir.value)

    def _render_string_literal(self, value: str) -> str:
        """Render a semantic STRING literal as a quoted, escaped C++ string."""
        return _cpp_string_literal(value)

    def _render_operand(
        self,
        ir: llir.Expr,
        *,
        parent_precedence: int,
        is_right_child: bool,
    ) -> str:
        rendered = self._render_expression(ir)
        child_precedence = self._expression_precedence(ir)
        needs_parentheses = child_precedence < parent_precedence

        if (
            type(ir) in (llir.BinOp, llir.Add, llir.Mul)
            and child_precedence == parent_precedence
        ):
            # The left child naturally parses first for left-associative binary
            # operators.  The right child does not, regardless of whether its
            # operator spelling matches the parent.
            needs_parentheses = is_right_child

        if needs_parentheses:
            return f"({rendered})"
        return rendered

    def _expression_precedence(self, ir: llir.Expr) -> int:
        if type(ir) is llir.Select:
            return self._CONDITIONAL_PRECEDENCE
        if type(ir) in (llir.BinOp, llir.Add, llir.Mul):
            return self._binary_precedence(cast(llir.BinOp, ir).op)
        if type(ir) in (llir.Cast, llir.UnaryOp, llir.Sizeof, llir.AddressOf):
            return self._UNARY_PRECEDENCE
        if (
            type(ir) is llir.FunctionCall
            or type(ir) is llir.MemberAccess
            or type(ir) is llir.MemberCall
            or type(ir) is llir.ArrayAccess
        ):
            return self._POSTFIX_PRECEDENCE
        if (
            type(ir) is llir.Literal
            or type(ir) is llir.QualifiedName
            or type(ir) is llir.Var
        ):
            return self._PRIMARY_PRECEDENCE
        raise CodegenError(
            f"No C++ precedence defined for LLIR expression type: {type(ir).__name__}",
            code="unhandled_supported_llir_node",
        )

    def _binary_precedence(self, op: str) -> int:
        try:
            return self._BINARY_PRECEDENCE[op]
        except KeyError as exc:
            raise CodegenError(
                f"Unsupported LLIR binary operator: {op!r}",
                code="invalid_binary_operator",
            ) from exc

    @staticmethod
    def _omp_num_threads_clause(ir: "llir.ForLoop") -> str:
        """`` num_threads(<expr>)`` when a work-aware thread cap is set, else ``""``."""
        expr = getattr(ir, "omp_num_threads", None)
        return f" num_threads({expr})" if expr else ""

    @staticmethod
    def _omp_schedule_clause(ir: "llir.ForLoop") -> str:
        """`` schedule(...)`` clause. An adaptive chunk expr (omp_chunk_expr)
        overrides the static chunk baked into omp_schedule."""
        chunk_expr = getattr(ir, "omp_chunk_expr", None)
        if chunk_expr:
            return f" schedule(dynamic, {chunk_expr})"
        if ir.omp_schedule:
            return f" schedule({ir.omp_schedule})"
        return ""

    def lower_loop_construct(
        self,
        ir: Union[llir.WhileLoop, llir.ForLoop, llir.ForLoopAuto],
        indent_level: int = 0,
    ) -> str:
        self._validate_direct_entry(ir)
        pragma_lines: List[str] = []
        if type(ir) is llir.WhileLoop:
            if type(ir.cond) not in EMITTED_LLIR_EXPRESSION_NODE_TYPES:
                raise CodegenError(
                    "LLIR WhileLoop.cond must be an exact expression",
                    code="invalid_while_loop_cond",
                )
            self._validate_statement_sequence(ir.body, "LLIR WhileLoop.body")
            header = f"while ({self.lower_llir(ir.cond)}) {{"
        elif type(ir) is llir.ForLoop:
            if ir.init is not None and type(ir.init) not in (
                llir.VarInit,
                llir.VarDecl,
            ):
                raise CodegenError(
                    "LLIR ForLoop.init must be an exact VarInit, VarDecl, or None",
                    code="invalid_for_loop_init",
                )
            if type(ir.cond) not in EMITTED_LLIR_EXPRESSION_NODE_TYPES:
                raise CodegenError(
                    "LLIR ForLoop.cond must be an exact expression",
                    code="invalid_for_loop_cond",
                )
            if type(ir.update) not in (
                llir.Increment,
                llir.FunctionCall,
                llir.Assign,
            ):
                raise CodegenError(
                    "LLIR ForLoop.update must be an exact supported update node",
                    code="invalid_for_loop_update",
                )
            self._validate_statement_sequence(ir.body, "LLIR ForLoop.body")
            for field in (
                "before_parallel_body",
                "pre_parallel_body",
                "post_parallel_body",
            ):
                value = getattr(ir, field)
                if value is not None:
                    self._validate_statement_sequence(value, f"LLIR ForLoop.{field}")
            if hasattr(ir, "_hoisted_ptr_decls"):
                self._validate_statement_sequence(
                    getattr(ir, "_hoisted_ptr_decls"),
                    "LLIR ForLoop._hoisted_ptr_decls",
                )
            form = _for_loop_form(ir)
            # Statements a field holds that the loop's form does not render would be
            # dropped from the kernel, and the names the analysis resolved in them
            # would have no place in its C++. The dense pointer hoist pass moves its
            # declarations ahead of the loop and leaves _hoisted_ptr_decls empty.
            unrendered = [
                field
                for field in _UNRENDERED_LOOP_FIELDS[form] + ("_hoisted_ptr_decls",)
                if getattr(ir, field, None)
            ]
            if unrendered:
                raise CodegenError(
                    f"LLIR ForLoop.{unrendered[0]} holds statements a loop rendered "
                    f"as {form.value!r} does not render",
                    code="unrendered_for_loop_statements",
                )
            # Atomic work-stealing: replace for loop with while + atomic counter
            if form is _LoopForm.ATOMIC:
                chunk_var = ir._atomic_chunk_var
                # The counter, the chunk's start and its end are codegen's own
                # identifiers; the chunk size is the prelude's variable.
                counter_var = self._temporary(ir._atomic_counter_var)
                start = self._temporary("_start")
                end = self._temporary("_end")
                loop_bound = ir._loop_bound
                loop_var = ir.init.var.name if ir.init else "i"
                # The loop this replaces counts in its own variable's type.  A
                # loop over a compressed level counts positions in ``int`` up
                # to an ``int`` end; a loop over a dense level counts
                # coordinates in ``int64_t`` up to an ``int64_t`` extent.  The
                # replacement was written for the first: with an extent as the
                # bound, ``std::min(_start + _chunk, A0_size)`` mixes ``int``
                # and ``int64_t`` and has no overload, so the kernel did not
                # build.  A 64-bit loop keeps its type throughout.
                #
                # The shared counter is int64_t whatever the loop's type.  Each
                # worker's last fetch_add, the one that finds the counter past
                # the bound, still adds a chunk, so with T workers the counter
                # ends at up to bound - 1 + (T + 1) x chunk.  An ``int`` counter
                # wraps there once the bound is within (T + 1) x chunk of
                # 2**31 - 1, and a worker that reads the wrapped, negative start
                # passes ``_start >= bound`` and runs iterations below zero.  The
                # start and the chunk end are therefore formed in int64_t, and
                # only the end, at most the bound, is narrowed to the loop's type.
                wide = ir.init is not None and ir.init.var.type is llir.DataType.INT64
                counter_type = "int64_t"
                loop_type = "int64_t" if wide else "int"
                chunk_end = (
                    f"std::min<int64_t>({start} + {chunk_var}, {loop_bound})"
                    if wide
                    else f"static_cast<int>(std::min<int64_t>({start} + {chunk_var}, "
                    f"{loop_bound}))"
                )
                loop_start = start if wide else f"static_cast<int>({start})"
                parts = []
                if ir.before_parallel_body:
                    parts.append(self.lower_llir(ir.before_parallel_body, indent_level))
                parts.extend(
                    [
                        self.lower_llir(
                            f"std::atomic<{counter_type}> {counter_var}{{0}};",
                            indent_level,
                        ),
                        self.lower_llir(
                            "#pragma omp parallel" + self._omp_num_threads_clause(ir),
                            indent_level,
                        ),
                        self.lower_llir("{", indent_level),
                    ]
                )
                if ir.pre_parallel_body:
                    parts.append(
                        self.lower_llir(ir.pre_parallel_body, indent_level + 1)
                    )
                # Atomic while loop
                parts.append(self.lower_llir(f"while (true) {{", indent_level + 1))
                parts.append(
                    self.lower_llir(
                        f"const {counter_type} {start} = {counter_var}.fetch_add({chunk_var}, std::memory_order_relaxed);",
                        indent_level + 2,
                    )
                )
                parts.append(
                    self.lower_llir(
                        f"if ({start} >= {loop_bound}) break;", indent_level + 2
                    )
                )
                parts.append(
                    self.lower_llir(
                        f"const {loop_type} {end} = {chunk_end};",
                        indent_level + 2,
                    )
                )
                parts.append(
                    self.lower_llir(
                        f"for ({loop_type} {loop_var} = {loop_start}; {loop_var} < {end}; {loop_var}++) {{",
                        indent_level + 2,
                    )
                )
                parts.append(self.lower_llir(ir.body, indent_level + 3))
                parts.append(self.lower_llir("}", indent_level + 2))  # close for
                parts.append(self.lower_llir("}", indent_level + 1))  # close while
                if ir.post_parallel_body:
                    parts.append(
                        self.lower_llir(ir.post_parallel_body, indent_level + 1)
                    )
                parts.append(self.lower_llir("}", indent_level))  # close parallel
                return "\n".join(parts)

            # When pre/post_parallel_body is set, split into:
            #   #pragma omp parallel { pre; #pragma omp for ...; post }
            if form is _LoopForm.PARALLEL_REGION:
                omp_for = "#pragma omp for" + self._omp_schedule_clause(ir)
                init_lowered = self.lower_llir(ir.init) if ir.init is not None else ";"
                for_header = (
                    f"for ({init_lowered} {self.lower_llir(ir.cond)};"
                    f" {self.lower_llir(ir.update, no_semicolon=True)}) {{"
                )
                parts = []
                if ir.before_parallel_body:
                    parts.append(self.lower_llir(ir.before_parallel_body, indent_level))
                parts.extend(
                    [
                        self.lower_llir(
                            "#pragma omp parallel" + self._omp_num_threads_clause(ir),
                            indent_level,
                        ),
                        self.lower_llir("{", indent_level),
                    ]
                )
                if ir.pre_parallel_body:
                    parts.append(
                        self.lower_llir(ir.pre_parallel_body, indent_level + 1)
                    )
                parts.append(self.lower_llir(omp_for, indent_level + 1))
                parts.append(self.lower_llir(for_header, indent_level + 1))
                parts.append(self.lower_llir(ir.body, indent_level + 2))
                parts.append(self.lower_llir("}", indent_level + 1))
                if ir.post_parallel_body:
                    parts.append(
                        self.lower_llir(ir.post_parallel_body, indent_level + 1)
                    )
                parts.append(self.lower_llir("}", indent_level))
                return "\n".join(parts)

            if ir.omp_parallel_for:
                omp_pragma = (
                    "#pragma omp parallel for"
                    + self._omp_num_threads_clause(ir)
                    + self._omp_schedule_clause(ir)
                )
                pragma_lines.append(omp_pragma)
            if ir.unroll:
                pragma_lines.append("#pragma unroll")
            if ir.simd:
                pragma_lines.append("#pragma omp simd")
            init_lowered = self.lower_llir(ir.init) if ir.init is not None else ";"
            header = (
                f"for ({init_lowered} {self.lower_llir(ir.cond)};"
                f" {self.lower_llir(ir.update, no_semicolon=True)}) {{"
            )
        elif type(ir) is llir.ForLoopAuto:
            if type(ir.var) is not llir.Var:
                raise CodegenError(
                    "LLIR ForLoopAuto.var must be an exact Var",
                    code="invalid_for_loop_auto_var",
                )
            if type(ir.array) not in EMITTED_LLIR_EXPRESSION_NODE_TYPES:
                raise CodegenError(
                    "LLIR ForLoopAuto.array must be an exact expression",
                    code="invalid_for_loop_auto_array",
                )
            self._validate_statement_sequence(ir.body, "LLIR ForLoopAuto.body")
            header = (
                f"for ({self._type_text(ir.var.type)} {self.lower_llir(ir.var)}"
                f" : {self.lower_llir(ir.array)}) {{"
            )
        else:
            raise CodegenError(
                f"No C++ codegen implemented for LLIR loop type: {type(ir).__name__}",
                code="invalid_llir_value",
            )

        loop_text = (
            self.lower_llir(header, indent_level)
            + "\n"
            + self.lower_llir(ir.body, indent_level + 1)
            + "\n"
            + self.lower_llir("}", indent_level)
        )
        if not pragma_lines:
            return loop_text

        pragma_text = "\n".join(
            self.lower_llir(pragma_line, indent_level) for pragma_line in pragma_lines
        )
        before_parallel = getattr(ir, "before_parallel_body", None)
        if before_parallel:
            return (
                self.lower_llir(before_parallel, indent_level)
                + "\n"
                + pragma_text
                + "\n"
                + loop_text
            )
        return pragma_text + "\n" + loop_text

    def lower_lambda_def(self, ir: llir.LambdaDef, indent_level: int = 0) -> str:
        """``auto NAME = [&](PARAMS) { BODY };``

        The reference capture is unconditional and deliberate: this node exists
        so two call sites can share one body, and every name the body reads that
        is not a parameter is a kernel local it must see by reference.
        """

        self._validate_direct_entry(ir)
        if type(ir) is not llir.LambdaDef:
            raise CodegenError(
                "lambda emission requires an exact LLIR LambdaDef; got "
                f"{type(ir).__name__}",
                code="unknown_llir_node",
            )
        if type(ir.params) not in (list, tuple):
            raise CodegenError(
                "LLIR LambdaDef.params must be a list or tuple",
                code="invalid_lambda_def_params",
            )
        for param in ir.params:
            if type(param) is not llir.Var:
                raise CodegenError(
                    "LLIR LambdaDef.params must hold exact LLIR Vars",
                    code="invalid_lambda_def_params",
                )
        self._validate_statement_sequence(ir.body, "LLIR LambdaDef.body")
        parameters = ", ".join(self._lower_typed_var(param) for param in ir.params)
        return "\n".join(
            [
                self.lower_llir(
                    f"auto {ir.var.name} = [&]({parameters}) {{", indent_level
                ),
                self.lower_llir(ir.body, indent_level + 1),
                self.lower_llir("};", indent_level),
            ]
        )

    def lower_conditional(self, ir: llir.IfThenElse, indent_level: int = 0) -> str:
        self._validate_direct_entry(ir)
        if type(ir) is not llir.IfThenElse:
            raise CodegenError(
                "conditional emission requires an exact LLIR IfThenElse; got "
                f"{type(ir).__name__}",
                code="unknown_llir_node",
            )
        if ir.cond is not None and type(ir.cond) not in (
            EMITTED_LLIR_EXPRESSION_NODE_TYPES
        ):
            raise CodegenError(
                "LLIR IfThenElse.cond must be an exact expression",
                code="invalid_if_then_else_cond",
            )
        if ir.then_body is not None:
            self._validate_statement_sequence(
                ir.then_body,
                "LLIR IfThenElse.then_body",
            )
        if ir.cond_list is not None:
            self._validate_expression_sequence(
                ir.cond_list,
                "LLIR IfThenElse.cond_list",
            )
        if ir.then_body_list is not None:
            if (
                type(ir.then_body_list) is not list
                and type(ir.then_body_list) is not tuple
            ):
                raise CodegenError(
                    "LLIR IfThenElse.then_body_list must be an exact list or tuple",
                    code="invalid_if_then_else_then_body_list",
                )
            for branch in ir.then_body_list:
                self._validate_statement_sequence(
                    branch,
                    "LLIR IfThenElse.then_body_list branch",
                )
        if ir.else_body is not None:
            self._validate_statement_sequence(
                ir.else_body,
                "LLIR IfThenElse.else_body",
            )
        result = ""
        if ir.cond_list:
            if not ir.then_body_list:
                raise CodegenError(
                    "LLIR IfThenElse with cond_list requires then_body_list",
                    code="invalid_llir_value",
                )
            if len(ir.cond_list) != len(ir.then_body_list):
                raise CodegenError(
                    "LLIR IfThenElse condition and body counts must match",
                    code="invalid_llir_value",
                )

            total_num_conds = len(ir.cond_list) + (1 if ir.else_body else 0)

            for i, cond in enumerate(ir.cond_list):
                if i == 0:
                    result += (
                        self.lower_llir(
                            f"if ({self.lower_llir(cond)}) {{", indent_level
                        )
                        + "\n"
                        + self.lower_llir(ir.then_body_list[i], indent_level + 1)
                        + "\n"
                    )
                elif ir.make_last_case_else and i == total_num_conds - 1:
                    result += (
                        self.lower_llir("} else {", indent_level)
                        + "\n"
                        + self.lower_llir(ir.then_body_list[i], indent_level + 1)
                        + "\n"
                    )
                else:
                    result += (
                        self.lower_llir(
                            f"}} else if ({self.lower_llir(cond)}) {{", indent_level
                        )
                        + "\n"
                        + self.lower_llir(ir.then_body_list[i], indent_level + 1)
                        + "\n"
                    )
        else:
            if ir.cond is None:
                raise CodegenError(
                    "LLIR IfThenElse requires a condition", code="invalid_llir_value"
                )
            if not ir.then_body:
                raise CodegenError(
                    "LLIR IfThenElse requires a then body", code="invalid_llir_value"
                )
            result += (
                self.lower_llir(f"if ({self.lower_llir(ir.cond)}) {{", indent_level)
                + "\n"
                + self.lower_llir(ir.then_body, indent_level + 1)
                + "\n"
            )

        if ir.else_body:
            result += (
                self.lower_llir("} else {", indent_level)
                + "\n"
                + self.lower_llir(ir.else_body, indent_level + 1)
                + "\n"
            )

        result += self.lower_llir("}", indent_level)
        return result

    def lower_function_definition(
        self, ir: llir.Function, indent_level: int = 0
    ) -> str:
        self._validate_direct_entry(ir)
        if type(ir) is not llir.Function:
            raise CodegenError(
                "function emission requires an exact LLIR Function; got "
                f"{type(ir).__name__}",
                code="unknown_llir_node",
            )
        self._validate_expression_sequence(ir.args, "LLIR Function.args")
        self._validate_statement_sequence(ir.body, "LLIR Function.body")
        if not all(type(arg) is llir.Var for arg in ir.args):
            invalid_types = [
                type(arg).__name__ for arg in ir.args if type(arg) is not llir.Var
            ]
            raise CodegenError(
                "LLIR Function arguments must be Var nodes; got "
                + ", ".join(invalid_types),
                code="invalid_llir_value",
            )
        args = cast(List[llir.Var], ir.args)
        if not all(arg.type for arg in args):
            raise CodegenError(
                "All LLIR Function arguments must have types", code="invalid_llir_value"
            )
        # The types this definition renders record the packaged headers they need
        # (``_type_text``); the definition's own list starts empty and the enclosing
        # one is restored after it.
        interface = ir.interface
        if interface is not None and type(interface) is not llir.KernelInterface:
            raise CodegenError(
                "LLIR Function.interface must be an exact KernelInterface; got "
                f"{type(interface).__name__}",
                code="invalid_llir_value",
            )
        ir, declared, unknown_macros, occupied = self._with_unambiguous_names(ir)
        enclosing_headers = self._packaged_headers
        self._packaged_headers = []
        enclosing_spelling = self._kernel_call_spelling
        if interface is not None:
            self._kernel_call_spelling = _KERNEL_CALL_SENTINEL
        self._function_depth += 1
        try:
            # A generated kernel's function is the library's own, called only by its
            # entry point (csrc/kernel_runtime.h, SCORCH_KERNEL_BODY).
            linkage = "SCORCH_KERNEL_BODY " if interface is not None else ""
            header = (
                f"{linkage}{self._type_text(ir.return_type)} {ir.name}"
                + "("
                + ", ".join(
                    self._lower_typed_var(arg) for arg in cast(List[llir.Var], ir.args)
                )
                + ") {"
            )
            placed_before = self._headers_placed
            body = self.lower_llir(ir.body, indent_level + 1)
            if self._headers_placed != placed_before:
                raise CodegenError(
                    f"function {ir.name!r} defines a function in its body",
                    code="invalid_llir_value",
                )
            definition = (
                self.lower_llir(header, indent_level)
                + "\n"
                + body
                + "\n"
                + self.lower_llir("}", indent_level)
            )
            needed = self._packaged_headers
        finally:
            self._function_depth -= 1
            self._packaged_headers = enclosing_headers
            self._kernel_call_spelling = enclosing_spelling
        definition, own = _spell_temporaries(definition, occupied)
        mine = {*declared, *own}
        if interface is not None:
            definition, spelling = _spell_kernel_call(definition, occupied)
            # The function's own name is codegen's too (_with_own_function_name); its
            # parameter's type is the package's (KERNEL_INTERFACE_NAMES), undefined as
            # a macro for the declarator alone.
            mine.update((spelling, ir.name))
            definition = _with_fixed_declarator(definition, ("ScorchKernelCall",))
        if interface is not None or unknown_macros:
            # Every name the function declares and every identifier codegen writes is
            # undefined as a macro for its length: a macro of any of these names would
            # replace it. The build's compiler lists the macros only where the build's
            # files are laid out (a header may define one only beside the real build
            # directory), and without a compiler they are unknown. A name the function
            # also spells with another meaning is a macro of no listed name (it would
            # have been renamed for it), and without a compiler there is none
            # (_needs_renaming).
            definition = _macro_guarded(definition, tuple(sorted(mine)))
        if interface is not None:
            definition += "\n" + _kernel_interface_text(ir.name, interface, occupied)
        headers = self._packaged_header_parts(needed)
        header_lines: List[Tuple[str, int, int]] = []
        line = 1
        for name, text in headers:
            last = line + text.count("\n")
            header_lines.append((name, line, last))
            # Each header is followed by a blank line (``_packaged_header_parts``).
            line = last + 2
        self._header_lines = tuple(header_lines)
        self._headers_placed += len(header_lines)
        if self._emission_depth == 0:
            self.packaged_header_lines = self._header_lines
        return "".join(text + "\n\n" for _, text in headers) + definition

    def _with_unambiguous_names(
        self, function: llir.Function
    ) -> Tuple[llir.Function, Tuple[str, ...], bool, FrozenSet[str]]:
        """``function``, or a copy of it in which each variable whose name means
        something else in C++ has another name (``_needs_renaming``: a macro of the
        kernel's translation unit, a keyword or predefined identifier, a function called
        in its scope); refuses (``generated_name_collision``) what no renaming here can
        fix.

        A variable named like a macro would be replaced by the macro's text, one named
        like a keyword does not compile, and one named like a function hides it from
        the calls in its scope. Each such variable's declaration and the uses bound to
        it (``_NameAnalysis.sites``) are renamed together, to a spelling no name of the
        function, no macro and no reserved word is (``_fresh_spelling``); every other
        use of the name keeps its meaning. Refused: a declaration that hides a variable
        already in scope or that its own initializer reads (``_NameAnalysis``), and such
        a variable whose name is also written in text the function holds unchanged
        (``_Binding.in_text``).

        A variable in scope where text written as C++ spells a macro is read by that
        text too (``_Binding.in_text``): the macro may expand to its name, so it keeps
        it, or the function is refused where it cannot (a macro ``CHOOSE()`` that
        expands to ``choose()`` read a local lambda the renaming had moved out of its
        way).

        A kernel's function (one with an interface) has a name of codegen's own
        (``_with_own_function_name``).

        Also returns the names the function then declares, and whether the translation
        unit's macros are unknown. With the build's compiler they are its macro
        inventory. Without one the source is built later by a compiler whose library's
        macros are unknown here, and the variables are renamed for the macros the
        package's own text defines and away from every name the function spells outside
        its variables (``_needs_renaming``). Each name a kernel's function declares, and
        each of a function rendered without a compiler, is undefined as a macro for its
        length (``_macro_guarded``). And returns the macros the identifiers codegen adds
        itself must avoid (``_spell_temporaries``, ``_spell_kernel_call``): the
        inventory, or without a compiler the package's own.

        Also refused: a call of a callable object the function declares
        (``llir.FunctionCall.local_callable`` True) with no variable of its name in scope
        (``local_callable_not_in_scope``), and a call whose meaning C++ leaves open
        (``ambiguous_function_call``: the innermost variable of its name cannot be
        called and one further out can).
        """

        analysis = _analyze_names(function)
        ambiguous = sorted(analysis.hiding | analysis.self_reads)
        if ambiguous:
            raise CodegenError(
                f"function {function.name!r} declares {ambiguous[0]!r} where a variable "
                "of that name is already in scope, or reads it in its own initializer: "
                "two of the program's tensor, index or workspace names give one "
                "generated name",
                code="generated_name_collision",
            )
        unbound = sorted(analysis.unbound_local_calls)
        if unbound:
            raise CodegenError(
                f"function {function.name!r} calls {unbound[0]!r} as a callable object "
                "it declares, and no variable of that name is in scope at the call",
                code="local_callable_not_in_scope",
            )
        open_calls = sorted(analysis.ambiguous_calls)
        if open_calls:
            raise CodegenError(
                f"function {function.name!r} calls {open_calls[0]!r} where the innermost "
                "variable of that name cannot be called and one further out can: the "
                "call names neither the function outside nor a callable object it "
                "declares; set llir.FunctionCall.local_callable",
                code="ambiguous_function_call",
            )
        inventory = _kernel_macro_names(analysis, self.compile_options)
        renamed, macros = _needs_renaming(analysis, inventory)
        for words, visible in analysis.verbatim_texts:
            if not words.isdisjoint(macros):
                for binding in visible:
                    binding.in_text = True
        fixed = sorted({binding.name for binding in renamed if binding.in_text})
        if fixed:
            raise CodegenError(
                f"function {function.name!r} declares {fixed[0]!r}, which needs another "
                "name in C++ and is also written in text the function holds unchanged",
                code="generated_name_collision",
            )
        declared = analysis.declared
        if renamed:
            function = _renamed(function, analysis, renamed, macros)
            declared = _analyze_names(function).declared
        if function.interface is not None:
            function = _with_own_function_name(function, analysis, macros)
        names = tuple(sorted(name for name in declared if _WORD.fullmatch(name)))
        return function, names, inventory is None, macros

    @staticmethod
    def _packaged_header_parts(names: Sequence[str]) -> List[Tuple[str, str]]:
        """Each packaged header of ``names`` with the text placed ahead of a function
        definition: the file's text without its trailing newlines, which the definition
        follows after one blank line.

        Placed in the kernel's own source, after the JIT preamble, so the kernel's name
        covers it; a function that renders only types the preamble defines gets none,
        and its source is unchanged.  Each header has an include guard, so a source
        with two functions that need one header defines it once.
        """
        if not names:
            return []
        from ..utils import packaged_header_text

        return [(name, packaged_header_text(name).rstrip("\n")) for name in names]
