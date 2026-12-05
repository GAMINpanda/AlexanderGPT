"""Extension interface for optional source-language structure and validation."""


class LanguageValidationError(ValueError):
    """A proposed source edit failed a language-specific structural check."""


class LanguageProvider:
    """Provide syntax-aware behavior for a set of file suffixes.

    Implement only the capabilities a language supports. The terminal agent keeps
    line-based search and edits as a fallback when no provider handles a file.
    """

    name = "Source"
    extensions = ()
    search_globs = ()

    def declaration_pattern(self, symbol_pattern):
        return None

    def declaration_name(self, line):
        return None

    def qualify_definition(self, source, line, path=None):
        return None

    def align_edit(self, source, replacement, first, last, shown_start, shown_end, adding_test):
        return first, last

    def insertion_anchor(self, source, shown_start, shown_end):
        return None

    def normalize_addition(self, source, replacement):
        return replacement

    def related_imports(self, path, source):
        return []

    def symbol_excerpt(self, path, source, symbols):
        return None

    def validate_edit(self, source, updated, *, path=None, test_task=False, baseline=None):
        return None

    def can_validate(self, path):
        """Whether this provider can validate syntax for the requested path."""
        return False
