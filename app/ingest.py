"""
STEP 1A - INGESTION: turn documents into citable chunks.
Each chunk gets an ID like "leave_policy.md#p3" (file name + paragraph number).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    chunk_id: str   # "leave_policy.md#p3" - what we cite
    doc: str        # "leave_policy.md"   - which file it came from
    title: str      # "Leave Policy"      - the document's heading
    paragraph: int  # 3                   - paragraph number, starting at 1
    text: str       # the paragraph itself


def split_paragraphs(raw: str) -> tuple[str, list[str]]:
    """Split one document into (title, [paragraph, paragraph, ...])."""
    title = ""
    paragraphs: list[str] = []
    # A paragraph ends at a blank line: newline, optional spaces, newline.
    for block in re.split(r"\n\s*\n", raw.strip()):
        # Join lines inside a paragraph into one clean line.
        block = " ".join(line.strip() for line in block.splitlines()).strip()
        if not block:
            continue
        # Lines starting with "#" are markdown headings, not content.
        if block.startswith("#"):
            title = title or block.lstrip("# ").strip()
            continue
        paragraphs.append(block)
    return title, paragraphs


def load_corpus(docs_dir: str | Path) -> list[Chunk]:
    """Read every .md and .txt file in a folder and return all chunks."""
    chunks: list[Chunk] = []
    for path in sorted(Path(docs_dir).glob("*")):
        if path.suffix.lower() not in {".md", ".txt"}:
            continue  # skip anything that isn't a text document
        title, paragraphs = split_paragraphs(path.read_text(encoding="utf-8"))
        for number, text in enumerate(paragraphs, start=1):
            chunks.append(Chunk(
                chunk_id=f"{path.name}#p{number}",
                doc=path.name,
                title=title or path.stem,
                paragraph=number,
                text=text,
            ))
    return chunks


# Run this file directly to see what it produces:  python -m app.ingest
if __name__ == "__main__":
    corpus = load_corpus("docs")
    print(f"Loaded {len(corpus)} chunks\n")
    for chunk in corpus:
        print(f"[{chunk.chunk_id}]  ({chunk.title})")
        print(f"   {chunk.text[:80]}...\n")