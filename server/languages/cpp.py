"""Lightweight C and C++ source navigation without a mandatory parser dependency.

The core provider offers conservative line-oriented discovery. Optional Tree-sitter
grammars add syntax-tree navigation and syntax checks. Neither mode resolves project
build configuration, macros, or overloads like the actual compiler/tooling can.
"""

import re
from functools import lru_cache
from pathlib import PurePosixPath

from .base import LanguageProvider, LanguageValidationError


@lru_cache(maxsize=2)
def _tree_sitter_language(module_name):
    try:
        from tree_sitter import Language
        grammar = __import__(module_name)
        return Language(grammar.language())
    except (ImportError, AttributeError, TypeError, ValueError):
        return None


class CppLanguage(LanguageProvider):
    name = "C/C++"
    extensions = (".c", ".h", ".cc", ".hh", ".cpp", ".hpp", ".cxx", ".hxx", ".ipp", ".tpp")
    search_globs = ("*.c", "*.h", "*.cc", "*.hh", "*.cpp", "*.hpp", "*.cxx", "*.hxx", "*.ipp", "*.tpp")

    _type_decl = re.compile(
        r"^\s*(?:typedef\s+)?(?:class|struct|union|enum(?:\s+class|\s+struct)?)\s+"
        r"(?:[A-Za-z_]\w*\s+)?([A-Za-z_]\w*)"
    )
    _function_decl = re.compile(
        r"^\s*(?:[A-Za-z_~][\w:<> ,*&]*\s+)?(~?[A-Za-z_]\w*)\s*\([^;{}]*\)"
        r"\s*(?:const\s*)?(?:noexcept(?:\s*\([^)]*\))?\s*)?(?:override\s*)?(?:final\s*)?[;{]"
    )
    _keywords = {"if", "for", "while", "switch", "catch", "sizeof", "alignof", "return", "requires"}

    def can_validate(self, path):
        return self._parser(path) is not None

    @staticmethod
    def _parser(path):
        """Use installed Tree-sitter grammars when available; keep zero-dependency fallback."""
        try:
            if PurePosixPath(path).suffix.casefold() == ".c":
                module_name = "tree_sitter_c"
            else:
                module_name = "tree_sitter_cpp"
            from tree_sitter import Parser
            language = _tree_sitter_language(module_name)
            return Parser(language) if language else None
        except (ImportError, AttributeError, TypeError, ValueError):
            return None

    def declaration_pattern(self, symbol_pattern):
        type_decl = (
            r"^[[:space:]]*(typedef[[:space:]]+)?(class|struct|union|enum)"
            r"([[:space:]]+(class|struct))?[[:space:]]+"
            rf"({symbol_pattern})([^[:alnum:]_]|$)"
        )
        function_decl = (
            r"^[[:space:]]*([[:alnum:]_~][[:alnum:]_:<> ,*&]*[[:space:]]+)?"
            rf"({symbol_pattern})[[:space:]]*\([^;{{}}]*\)[[:space:]]*"
            r"(const[[:space:]]*)?(noexcept([[:space:]]*\([^)]*\))?[[:space:]]*)?"
            r"(override[[:space:]]*)?(final[[:space:]]*)?([;{]|$)"
        )
        return f"({type_decl})|({function_decl})"

    def declaration_name(self, line):
        match = self._type_decl.match(line)
        if match:
            return match.group(1)
        match = self._function_decl.match(line)
        if match and match.group(1) not in self._keywords:
            return match.group(1)
        return None

    def qualify_definition(self, source, line, path=None):
        lines = source.splitlines()
        if not 1 <= line <= len(lines):
            return None
        name = self.declaration_name(lines[line - 1])
        if not name:
            return None
        parser = self._parser(path or "source.cpp")
        if parser:
            encoded = source.encode("utf-8")
            tree = parser.parse(encoded)
            row = line - 1
            scopes = []
            target = None

            stack = [tree.root_node]
            while stack:
                node = stack.pop()
                if not (node.start_point.row <= row <= node.end_point.row):
                    continue
                if node.type in {"function_definition", "class_specifier", "struct_specifier",
                                 "union_specifier", "enum_specifier", "declaration"}:
                    field = node.child_by_field_name("name")
                    if field and encoded[field.start_byte:field.end_byte].decode("utf-8", errors="replace").strip("~") == name:
                        target = node
                        break
                stack.extend(reversed(node.children))
            node = target
            while node:
                if node.type in {"namespace_definition", "class_specifier", "struct_specifier"}:
                    field = node.child_by_field_name("name")
                    if field:
                        scopes.append(encoded[field.start_byte:field.end_byte].decode("utf-8", errors="replace"))
                node = node.parent
            if scopes:
                return {"name": ".".join((*reversed(scopes), name)), "bases": ()}
        # Without an installed grammar, return a useful source pointer without
        # guessing namespace or class scope from brace counts.
        return {"name": name, "bases": ()}

    def related_imports(self, path, source):
        parent = PurePosixPath(path).parent
        found = []
        for match in re.finditer(r"^\s*#\s*include\s*\"([^\"]+)\"", source, re.M):
            include = PurePosixPath(match.group(1))
            candidates = {include.as_posix(), (parent / include).as_posix()}
            found.append((tuple(sorted(candidates)), ()))
        return found

    def symbol_excerpt(self, path, source, symbols):
        wanted = {symbol.casefold() for symbol in symbols}
        parser = self._parser(path)
        if parser:
            encoded = source.encode("utf-8")
            tree = parser.parse(encoded)
            candidates = []

            stack = [tree.root_node]
            while stack:
                node = stack.pop()
                if node.type in {"function_definition", "class_specifier", "struct_specifier",
                                 "union_specifier", "enum_specifier", "declaration"}:
                    field = node.child_by_field_name("name")
                    if field:
                        name = encoded[field.start_byte:field.end_byte].decode("utf-8", errors="replace")
                        if not wanted or name.casefold() in wanted:
                            candidates.append((node, name))
                stack.extend(reversed(node.children))
            if candidates:
                node, name = min(candidates, key=lambda pair: pair[0].end_byte - pair[0].start_byte)
                excerpt = encoded[node.start_byte:min(node.end_byte, node.start_byte + 1500)].decode(
                    "utf-8", errors="replace"
                )
                line = node.start_point.row + 1
                return {"name": path, "line": line, "text": excerpt, "language": self.name,
                        "definition": name, "definition_line": line}
        lines = source.splitlines()
        for index, line in enumerate(lines):
            name = self.declaration_name(line)
            if not name or wanted and name.casefold() not in wanted:
                continue
            first = index
            # Preserve a short declaration/body window. Brace-aware extraction
            # requires a real C++ lexer, so large functions remain bounded here.
            text = "\n".join(lines[first:min(len(lines), first + 24)])[:1500]
            return {"name": path, "line": first + 1, "text": text, "language": self.name,
                    "definition": name, "definition_line": first + 1}
        return None

    def validate_edit(self, source, updated, *, path=None, test_task=False, baseline=None):
        parser = self._parser(path or "source.cpp")
        if not parser:
            return None
        before = parser.parse(source.encode("utf-8"))
        if before.root_node.has_error:
            # Existing parse errors make a simple syntax delta unreliable.
            return None
        tree = parser.parse(updated.encode("utf-8"))
        if tree.root_node.has_error:
            errors = []

            def find_errors(node):
                if node.type == "ERROR" or node.is_missing:
                    errors.append(node)
                for child in node.children:
                    find_errors(child)

            find_errors(tree.root_node)
            first = min(errors, key=lambda node: node.start_byte) if errors else tree.root_node
            raise LanguageValidationError(
                f"C/C++ parser found a syntax error near line {first.start_point.row + 1}. "
                "Check the proposal with the project's compiler and build flags."
            )
        return None
