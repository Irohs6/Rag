"""Split corpus files into searchable passages and source spans."""

import ast

from .data_models import MinimalSource
import re


class Chunker:
    """Split Python and text files while preserving source coordinates."""

    @staticmethod
    def _get_heading_context(
        headings: list[re.Match],
        start: int,
    ) -> str:
        """Return the Markdown heading hierarchy active at an offset.

        Args:
            headings: Heading matches ordered by position.
            start: Character offset at which context is needed.

        Returns:
            Active heading titles joined by newlines.
        """
        hierarchy: list[tuple[int, str]] = []

        for heading in headings:
            if heading.start() >= start:
                break

            level = len(heading.group(1))
            title = heading.group(2)

            while hierarchy and hierarchy[-1][0] >= level:
                hierarchy.pop()

            hierarchy.append((level, title))

        return "\n".join(title for _, title in hierarchy)

    @staticmethod
    def chunk_markdown(
        file_path: str,
        text: str,
        max_chunk_size: int,
    ) -> list[tuple[str, MinimalSource]]:
        """Split Markdown or plain text at paragraph boundaries.

        Args:
            file_path: Path used in returned source locations.
            text: Original file contents.
            max_chunk_size: Maximum original span length in characters.

        Returns:
            Indexed passages and their original source spans.
        """
        chunks: list[tuple[str, MinimalSource]] = []
        start = 0

        headings: list[re.Match] = []

        if file_path.endswith(".md"):
            headings = list(re.finditer(
                r"(?m)^(#{1,6})[ \t]+(.+)$", text
            ))

        while start < len(text):
            end = min(start + max_chunk_size, len(text))

            if end < len(text):
                last_break = text.rfind("\n\n", start, end)

                if last_break != -1:
                    end = last_break + 2

            source = MinimalSource(
                file_path=file_path,
                first_character_index=start,
                last_character_index=end,
            )

            passage = text[start:end]

            heading_context = Chunker._get_heading_context(headings, start)
            if heading_context:
                passage = heading_context + "\n" + passage

            chunks.append((passage, source))

            if end == len(text):
                break

            words = list(re.finditer(r"\S+", text[start:end]))

            overlap = 65

            if 0 < overlap < len(words):
                start += words[-overlap].start()
            else:
                start = end

        return chunks

    @staticmethod
    def chunk_python(
        file_path: str,
        text: str,
        max_chunk_size: int,
    ) -> list[tuple[str, MinimalSource]]:
        """Split top-level Python functions and classes using the AST.

        Args:
            file_path: Path used for source locations and syntax errors.
            text: Original Python source code.
            max_chunk_size: Maximum original span length in characters.

        Returns:
            Indexed passages and their original source spans.
        """
        tree = ast.parse(text, filename=file_path)
        chunks: list[tuple[str, MinimalSource]] = []

        line_starts = [0]

        for match in re.finditer(r"\n", text):
            line_starts.append(match.end())
        if line_starts[-1] != len(text):
            line_starts.append(len(text))

        for node in tree.body:
            if not isinstance(
                node,
                (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
            ):
                continue

            first_line = node.lineno

            if node.decorator_list:
                first_line = node.decorator_list[0].lineno

            last_line = node.end_lineno
            if last_line is None:
                continue

            start = line_starts[first_line - 1]
            end = line_starts[last_line]

            chunk_start = start

            while chunk_start < end:
                chunk_end = min(chunk_start + max_chunk_size, end)

                if chunk_end < end:
                    last_break = text.rfind(
                        "\n", chunk_start, chunk_end
                    )

                    if last_break != -1:
                        chunk_end = last_break + 1

                source = MinimalSource(
                    file_path=file_path,
                    first_character_index=chunk_start,
                    last_character_index=chunk_end,
                )

                passage = text[chunk_start:chunk_end]

                if isinstance(node, ast.ClassDef):
                    passage = node.name + "\n" + passage

                chunks.append((passage, source))

                chunk_start = chunk_end

        return chunks
