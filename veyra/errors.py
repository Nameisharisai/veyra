"""Diagnostics shared by the parser, static checks and interpreter."""


class VeyraError(Exception):
    def __init__(self, message, line=1, col=1):
        super().__init__(message)
        self.message = message
        self.line = line
        self.col = col
        self.frames = []

    def __str__(self):
        return f"{self.line}:{self.col}: {self.message}"

    def render(self, source, filename="<input>"):
        lines = source.split("\n")
        line = lines[self.line - 1] if 1 <= self.line <= len(lines) else ""
        col = max(0, self.col - 1)
        start = max(0, col - 70)
        prefix = "…" if start else ""
        excerpt = prefix + line[start:start + 140].expandtabs(4)
        caret = len(prefix) + len(line[start:col].expandtabs(4))
        diagnostic = f"{filename}:{self}\n  {excerpt}\n  {' ' * caret}^"
        for name, row, column in self.frames[:8]:
            diagnostic += f"\n  called {name} at {filename}:{row}:{column}"
        if len(self.frames) > 8:
            diagnostic += f"\n  … {len(self.frames) - 8} more calls"
        return diagnostic
