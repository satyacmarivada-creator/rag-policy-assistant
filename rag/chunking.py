"""Split policy documents into chunks.

Three strategies, compared in the evaluation (eval/results.md):
- section:       one chunk per "## " section, with the document title and section heading in front
                 ("contextual header"), so a chunk about "Sick leave" says it is from the Leave Policy.
- section-plain: the same chunks without the header.
- fixed:         windows of FIXED_WORDS words with FIXED_OVERLAP words of overlap, ignoring headings.
"""
import re
from dataclasses import dataclass, field
from pathlib import Path

FIXED_WORDS = 80
FIXED_OVERLAP = 20


@dataclass
class Chunk:
    id: str                 # e.g. leave-policy#parental-leave or leave-policy@3
    doc: str                # document id: file name without .md
    title: str              # document title
    section: str            # section heading ("" for fixed chunks that start mid-document)
    text: str               # what is shown and given to the model
    sections: list[str] = field(default_factory=list)   # section slugs the chunk covers (for evaluation)


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def parse(path: Path) -> tuple[str, list[tuple[str, str]]]:
    """(title, [(section heading, section body)]). Text before the first section is the "Overview"."""
    title, sections, heading, lines = path.stem, [], "Overview", []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            if any(l.strip() for l in lines):
                sections.append((heading, "\n".join(lines).strip()))
            heading, lines = line[3:].strip(), []
        else:
            lines.append(line)
    if any(l.strip() for l in lines):
        sections.append((heading, "\n".join(lines).strip()))
    return title, sections


def chunk_document(path: Path, strategy: str = "section") -> list[Chunk]:
    doc = path.stem
    title, sections = parse(path)
    if strategy in ("section", "section-plain"):
        chunks = []
        for heading, body in sections:
            text = f"{title} > {heading}\n{body}" if strategy == "section" else body
            chunks.append(Chunk(f"{doc}#{slug(heading)}", doc, title, heading, text, [slug(heading)]))
        return chunks
    if strategy == "fixed":
        words = []  # (word, section slug)
        for heading, body in sections:
            words += [(w, slug(heading)) for w in body.split()]
        chunks, step = [], FIXED_WORDS - FIXED_OVERLAP
        for n, start in enumerate(range(0, max(len(words) - FIXED_OVERLAP, 1), step)):
            window = words[start:start + FIXED_WORDS]
            covered = list(dict.fromkeys(s for _, s in window))
            chunks.append(Chunk(f"{doc}@{n}", doc, title, "", " ".join(w for w, _ in window), covered))
        return chunks
    raise ValueError(f"Unknown chunking strategy: {strategy}")


def chunk_corpus(docs_dir: Path, strategy: str = "section") -> list[Chunk]:
    return [c for p in sorted(docs_dir.glob("*.md")) for c in chunk_document(p, strategy)]
