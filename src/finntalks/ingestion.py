"""Download public filings and build page-local, overlapping word chunks."""

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import requests
from pypdf import PdfReader

from finntalks.io import fingerprint, write_json, write_jsonl

HEADING = re.compile(r"^\s*ITEM\s+(\d{1,2}[A-C]?)\s*[.:-]?\s+", re.IGNORECASE)


def download(manifest_path):
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    receipts = []
    for filing in manifest:
        path = Path(filing["path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            response = requests.get(
                filing["url"],
                timeout=90,
                headers={"User-Agent": "FinnTalks/0.1 public-filing-research"},
            )
            response.raise_for_status()
            if not response.content.startswith(b"%PDF"):
                raise ValueError(f"Not a PDF: {filing['url']}")
            path.write_bytes(response.content)
        if not path.read_bytes().startswith(b"%PDF"):
            raise ValueError(f"Invalid cached PDF: {path}")
        receipts.append(
            {
                **filing,
                "sha256": fingerprint(path),
                "checked_at": datetime.now(timezone.utc).isoformat(),
            }
        )
        print(f"Ready: {path}", flush=True)
    write_json(Path(manifest_path).with_name("download_receipts.json"), receipts)


def split_words(text, size=150, overlap=30):
    if size < 1 or not 0 <= overlap < size:
        raise ValueError("Require 0 <= overlap < chunk size")
    words = text.split()
    for start in range(0, len(words), size - overlap):
        yield " ".join(words[start : start + size])
        if start + size >= len(words):
            break


def ingest(manifest_path, output, size=150, overlap=30):
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    chunks = []
    sources = []
    for filing in manifest:
        reader = PdfReader(filing["path"])
        section = "Unknown"
        sources.append({**filing, "sha256": fingerprint(filing["path"])})
        for page_number, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ""
            # A contents page must not set the inherited section for later pages.
            headings = [m for line in text.splitlines() if (m := HEADING.match(line))]
            toc = len(headings) >= 4 or "table of contents" in text[:250].lower()
            blocks = []
            current = []
            for line in text.splitlines():
                heading = HEADING.match(line) if not toc else None
                if heading:
                    if current:
                        blocks.append((section, "\n".join(current)))
                    current = []
                    section = "Item " + heading.group(1).upper()
                current.append(line)
            if current:
                blocks.append(("Contents" if toc else section, "\n".join(current)))
            index = 0
            for label, block in blocks:
                for piece in split_words(block, size, overlap):
                    if len(piece.split()) < 12:
                        continue
                    chunks.append(
                        {
                            "id": (
                                f"{filing['ticker']}-{filing['fiscal_year']}"
                                f"-p{page_number:03d}-c{index:02d}"
                            ),
                            "text": piece,
                            "ticker": filing["ticker"],
                            "fiscal_year": filing["fiscal_year"],
                            "document_section": label,
                            "page": page_number,
                            "source": filing["url"],
                        }
                    )
                    index += 1
        print(f"Parsed: {filing['ticker']} ({len(reader.pages)} pages)", flush=True)
    if not chunks:
        raise ValueError("No extractable text; scanned PDFs need OCR")
    write_jsonl(output, chunks)
    write_json(
        Path(output).with_suffix(".manifest.json"),
        {
            "chunk_words": size,
            "overlap_words": overlap,
            "sources": sources,
            "chunks": len(chunks),
            "corpus_sha256": fingerprint(output),
            "section_quality": "Heuristic; review before using section filters",
        },
    )
    return chunks
