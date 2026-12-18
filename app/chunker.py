from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    domain: str
    title: str
    entity_code: str
    section: str
    allowed_roles: list[str]
    kb_version: str
    text: str
    has_table: bool = False
    broken_table: bool = False

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "domain": self.domain,
            "title": self.title,
            "entity_code": self.entity_code,
            "section": self.section,
            "allowed_roles": self.allowed_roles,
            "kb_version": self.kb_version,
            "text": self.text,
            "char_len": len(self.text),
            "has_table": self.has_table,
            "broken_table": self.broken_table,
        }


def _detect_broken_table(chunk_text: str) -> tuple[bool, bool]:
    """Detect whether a chunk contains a Markdown table and whether it was sliced mid-table."""
    table_lines = [line for line in chunk_text.splitlines() if line.strip().startswith("|") and line.strip().endswith("|")]
    has_table = len(table_lines) >= 1 or ("|" in chunk_text and "---" in chunk_text)
    if not has_table:
        return False, False
    has_separator = any("---" in line for line in table_lines)
    # A valid complete markdown table has header + separator + at least 1 data row
    broken = not (has_separator and len(table_lines) >= 3)
    return True, broken


def fixed_size_chunk_document(doc: dict, kb_version: str, chunk_size: int = 160, overlap: int = 25) -> list[Chunk]:
    """Naive fixed-length character chunking (baseline used to visualize broken tables & lost context)."""
    raw = f"# {doc['title']}\n\n{doc['markdown']}"
    chunks: list[Chunk] = []
    start = 0
    idx = 1
    n = len(raw)
    while start < n:
        end = min(start + chunk_size, n)
        piece = raw[start:end].strip()
        has_tbl, broken_tbl = _detect_broken_table(piece)
        chunks.append(
            Chunk(
                chunk_id=f"{doc['doc_id']}#F{idx}",
                doc_id=doc["doc_id"],
                domain=doc["domain"],
                title=doc["title"],
                entity_code=doc["entity_code"],
                section=f"固定切片 #{idx}",
                allowed_roles=list(doc["allowed_roles"]),
                kb_version=kb_version,
                text=piece,
                has_table=has_tbl,
                broken_table=broken_tbl,
            )
        )
        if end == n:
            break
        start = max(end - overlap, start + 1)
        idx += 1
    return chunks


def domain_structured_chunk_document(doc: dict, kb_version: str) -> list[Chunk]:
    """
    Production-pattern domain-structured chunking:
    - Splits along semantic section boundaries (`## ...`), keeping Markdown tables intact inside their section.
    - Injects parent entity header (`[文档标题 | 标识 | 章节]`) into every chunk so retrieval never loses entity binding.
    """
    md = doc["markdown"].strip()
    parts = re.split(r"(?m)^##\s+", md)
    chunks: list[Chunk] = []
    idx = 1
    for part in parts:
        part = part.strip()
        if not part:
            continue
        lines = part.splitlines()
        section_name = lines[0].strip()
        body = "\n".join(lines[1:]).strip()
        if not body:
            continue
        contextualized = f"[{doc['entity_code']} · {doc['title']} | {section_name}]\n{body}"
        has_tbl, broken_tbl = _detect_broken_table(body)
        chunks.append(
            Chunk(
                chunk_id=f"{doc['doc_id']}#S{idx}",
                doc_id=doc["doc_id"],
                domain=doc["domain"],
                title=doc["title"],
                entity_code=doc["entity_code"],
                section=section_name,
                allowed_roles=list(doc["allowed_roles"]),
                kb_version=kb_version,
                text=contextualized,
                has_table=has_tbl,
                broken_table=broken_tbl,
            )
        )
        idx += 1
    return chunks
