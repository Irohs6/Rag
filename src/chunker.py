import ast

from .data_models import MinimalSource


class Chunker:

    @staticmethod
    def chunk_markdown(
        file_path: str,
        text: str,
        max_chunk_size: int,
    ) -> list[MinimalSource]:
        if max_chunk_size <= 0:
            raise ValueError("max_chunk_size must be greater than 0")

        chunks: list[MinimalSource] = []
        start = 0

        while start < len(text):
            end = min(start + max_chunk_size, len(text))

            if end == len(text):
                chunks.append(
                    MinimalSource(
                        file_path=file_path,
                        first_character_index=start,
                        last_character_index=end,
                    )
                )
                break

            dot = text.rfind(".", start, end)
            newline = text.rfind("\n", start, end)

            if dot == -1 and newline == -1:
                space = text.rfind(" ", start, end)
                cut = end if space == -1 else space + 1
            else:
                cut = max(dot, newline) + 1

            chunks.append(
                MinimalSource(
                    file_path=file_path,
                    first_character_index=start,
                    last_character_index=cut,
                )
            )

            chunk_len = cut - start

            if chunk_len >= 200:
                overlap = int(chunk_len * 0.15)
            elif chunk_len >= 2:
                overlap = min(30, chunk_len // 2)
            else:
                overlap = 0

            # Avancer au moins d'un caractère pour éviter de boucler.
            next_start = max(start + 1, cut - overlap)

            # Reprendre après un espace pour éviter de couper un mot.
            space = text.find(" ", next_start, cut)
            start = space + 1 if space != -1 else next_start

        return chunks

    @staticmethod
    def chunk_python(
        file_path: str,
        text: str,
        max_chunk_size: int,
    ) -> list[MinimalSource]:
        if max_chunk_size <= 0:
            raise ValueError("max_chunk size greater than 0 is required")

        parse_code = ast.parse(text)
        chunks = []

        # Position de départ de chaque ligne dans text.
        line_starts = [0]
        for line in text.splitlines(keepends=True):
            line_starts.append(line_starts[-1] + len(line))

        for element in parse_code.body:
            if isinstance(
                element,
                (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
            ):
                first_line = element.lineno

                # Inclure les décorateurs dans le chunk.
                if element.decorator_list:
                    first_line = element.decorator_list[0].lineno

                last_line = element.end_lineno
                if last_line is None:
                    continue

                start = line_starts[first_line - 1]
                end = line_starts[last_line]

                # Découper davantage les blocs trop longs.
                for chunk_start in range(start, end, max_chunk_size):
                    chunk_end = min(chunk_start + max_chunk_size, end)

                    chunks.append(
                        MinimalSource(
                            file_path=file_path,
                            first_character_index=chunk_start,
                            last_character_index=chunk_end,
                        )
                    )
        return chunks
