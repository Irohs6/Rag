import ast

from .data_models import MinimalSource
import re


class Chunker:

    @staticmethod
    def chunk_markdown(
        file_path: str,
        text: str,
        max_chunk_size: int,
        overlap: int,
    ) -> list[MinimalSource]:
        if max_chunk_size <= 0:
            raise ValueError("max_chunk size greater than 0 is required")

        if overlap < 0:
            raise ValueError("overlap must be non-negative")

        chunks = []
        start = 0

        while start < len(text):
            end = min(start + max_chunk_size, len(text))

            # Si tout le texte restant tient, inutile de chercher un point.
            if end < len(text):
                last_break = text.rfind("\n\n", start, end)

                if last_break != -1:
                    end = last_break + 2

            chunks.append(
                MinimalSource(
                    file_path=file_path,
                    first_character_index=start,
                    last_character_index=end,
                )
            )
            if end == len(text):
                break

            next_start = end

            if overlap > 0:
                word = list(re.finditer(r"\S+", text[start:end]))
                if len(word) > overlap:
                    next_start = start + word[-overlap].start()

            start = next_start

        return chunks

    @staticmethod
    def chunk_python(
        file_path: str,
        text: str,
        max_chunk_size: int,
    ) -> list[tuple[str, MinimalSource]]:
        if max_chunk_size <= 0:
            raise ValueError("max_chunk size greater than 0 is required")

        parse_code = ast.parse(text)
        chunks = []

        line_starts = [0]
        for line in text.splitlines(keepends=True):
            line_starts.append(line_starts[-1] + len(line))

        for element in parse_code.body:
            if isinstance(
                element,
                (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
            ):
                first_line = element.lineno

                if element.decorator_list:
                    first_line = element.decorator_list[0].lineno

                last_line = element.end_lineno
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

                    if isinstance(element, ast.ClassDef):
                        passage = element.name + "\n" + passage

                    chunks.append((passage, source))

                    chunk_start = chunk_end

        return chunks
