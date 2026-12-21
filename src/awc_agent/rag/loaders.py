from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import frontmatter

Metadata = dict[str, str | int | float | bool]


@dataclass
class RawDoc:
    text: str
    metadata: Metadata = field(default_factory=dict)


def _normalize(value: object) -> str | int | float | bool:
    # Chroma metadata only accepts scalars, so flatten lists and dates.
    if isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, list):
        return ", ".join(str(v) for v in value)
    return str(value)


def load_markdown(path: Path) -> RawDoc:
    post = frontmatter.load(path)
    metadata = {k: _normalize(v) for k, v in post.metadata.items()}
    metadata["source"] = path.name
    return RawDoc(text=post.content, metadata=metadata)


def load_markdown_dir(directory: Path) -> list[RawDoc]:
    return [load_markdown(p) for p in sorted(directory.glob("*.md"))]
