"""
Structured chunker for SDK documentation.

Chunking strategy:
- Function-granular chunks: each chunk centers on a single function / API entry.
- Uses a combination of heading markers and code-block boundaries to detect
  function-level sections.
- Falls back to token-based sliding window when structure is ambiguous.
- Each chunk carries metadata: camera_brand, sdk_version, function_name,
  category, source_file, chunk_index.
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .parsers import parse_document

logger = logging.getLogger(__name__)

# ============================================================================
# Data types
# ============================================================================


@dataclass
class ChunkMetadata:
    """Metadata attached to each chunk."""

    camera_brand: str = "unknown"
    sdk_version: str = "unknown"
    function_name: str = "unknown"
    category: str = "general"
    source_file: str = ""
    chunk_index: int = 0


@dataclass
class Chunk:
    """Represents a single chunk of documentation text."""

    text: str
    metadata: ChunkMetadata = field(default_factory=ChunkMetadata)

    def to_dict(self) -> Dict[str, object]:
        """Serialize chunk to dictionary for downstream use."""
        return {
            "text": self.text,
            "metadata": {
                "camera_brand": self.metadata.camera_brand,
                "sdk_version": self.metadata.sdk_version,
                "function_name": self.metadata.function_name,
                "category": self.metadata.category,
                "source_file": self.metadata.source_file,
                "chunk_index": self.metadata.chunk_index,
            },
        }


# ============================================================================
# Public API
# ============================================================================


def chunk_document(
    parsed_doc: Dict[str, object],
    chunk_size: int = 512,
    overlap: int = 64,
) -> List[Chunk]:
    """Split a parsed document into structured chunks.

    Prefers function-level splitting via heading/code-block detection.
    Falls back to a sliding window for unstructured text.

    Args:
        parsed_doc: Output of parse_document() — {"text": ..., "metadata": {...}}.
        chunk_size: Target chunk size in estimated tokens.
        overlap: Overlap between consecutive chunks in estimated tokens.

    Returns:
        List of Chunk objects with enriched metadata.
    """
    text = _safe_str(parsed_doc.get("text", ""))
    file_meta = _safe_dict(parsed_doc.get("metadata", {}))
    source_file = _safe_str(file_meta.get("source_file", ""))
    camera_brand = _safe_str(file_meta.get("camera_brand", "unknown"))
    sdk_version = _safe_str(file_meta.get("sdk_version", "unknown"))

    if not text.strip():
        logger.warning("Empty document: %s", source_file)
        return []

    # Attempt function-level splitting
    sections = _split_by_functions(text)

    chunks: List[Chunk] = []

    for sec_idx, section_text in enumerate(sections):
        if not section_text.strip():
            continue

        # If a section is still too large, further split via sliding window
        sub_texts = _sliding_window_split(section_text, chunk_size, overlap)

        for sub_idx, sub_text in enumerate(sub_texts):
            if not sub_text.strip():
                continue

            function_name = _extract_function_name(sub_text)
            category = _infer_category(sub_text, source_file)

            chunks.append(
                Chunk(
                    text=sub_text.strip(),
                    metadata=ChunkMetadata(
                        camera_brand=camera_brand,
                        sdk_version=sdk_version,
                        function_name=function_name,
                        category=category,
                        source_file=source_file,
                        chunk_index=len(chunks),
                    ),
                )
            )

    logger.debug("Chunked %s → %d chunks", source_file, len(chunks))
    return chunks


# ============================================================================
# Section splitting
# ============================================================================


def _split_by_functions(text: str) -> List[str]:
    """Split text by function-level boundaries.

    Detects boundaries at:
    - Markdown/HTML headings that look like function names (snake_case / camelCase)
    - Code fence starts (```) preceded by a function description
    - Lines starting with function signature patterns

    Args:
        text: Full document text.

    Returns:
        List of section strings.
    """
    # Headers that likely indicate a function section
    # e.g. "### open_device()", "# Camera.connect", "## 3.1 init_system"
    heading_pattern = re.compile(
        r"^#{1,4}\s+(.*?(?:\(\)|\(.*?\)|[A-Z][a-z]+(?:\.[A-Z][a-z]+)+).*)$",
        re.MULTILINE,
    )

    # Lines that look like a function signature
    # e.g. "int Camera_Init(HANDLE* phCamera)", "def connect(ip: str) -> bool"
    sig_pattern = re.compile(
        r"^(?:(?:static\s+|virtual\s+|inline\s+|extern\s+)*"
        r"(?:int|void|bool|char|float|double|long|short|unsigned|HANDLE|HRESULT|"
        r"def\s+|async\s+def\s+|public\s+|private\s+|protected\s+)*"
        r"\w+\s*\([^)]*\)\s*(?:const\s*)?(?:\{|;|:)?)$",
        re.MULTILINE,
    )

    # Collect split positions
    split_positions: List[int] = []
    for pattern in (heading_pattern, sig_pattern):
        for m in pattern.finditer(text):
            split_positions.append(m.start())

    # Also split on code fence boundaries: ``` preceded by a blank line + description
    code_fence_start = re.compile(r"\n```", re.MULTILINE)
    for m in code_fence_start.finditer(text):
        split_positions.append(m.start() + 1)  # +1 to split after the newline

    if not split_positions:
        return [text]

    split_positions = sorted(set(split_positions))
    sections: List[str] = []

    prev = 0
    for pos in split_positions:
        if pos > prev:
            sections.append(text[prev:pos].strip())
        prev = pos
    # Last section
    if prev < len(text):
        sections.append(text[prev:].strip())

    # Merge very small adjacent sections into neighbours
    sections = _merge_small_sections(sections, min_chars=100)
    return sections


def _merge_small_sections(sections: List[str], min_chars: int = 100) -> List[str]:
    """Merge sections that are too small into the preceding section.

    Args:
        sections: List of text sections.
        min_chars: Minimum character count for a standalone section.

    Returns:
        Merged list of sections.
    """
    if len(sections) <= 1:
        return sections

    merged: List[str] = [sections[0]]

    for sec in sections[1:]:
        if len(sec) < min_chars and merged:
            merged[-1] = merged[-1] + "\n\n" + sec
        else:
            merged.append(sec)

    return merged


# ============================================================================
# Sliding window fallback
# ============================================================================


def _sliding_window_split(text: str, chunk_size: int, overlap: int) -> List[str]:
    """Split text with a sliding window using estimated token count.

    Uses whitespace-based word count as a proxy for tokens.
    (Whitespace words × 1.3 ≈ BPE tokens for English text.)

    Args:
        text: Input text.
        chunk_size: Target size in tokens.
        overlap: Overlap in tokens.

    Returns:
        List of text windows.
    """
    words = text.split()
    if not words:
        return []

    # Approximate: 1 word ≈ 1.3 tokens for English
    word_chunk_size = max(1, int(chunk_size / 1.3))
    word_overlap = max(0, int(overlap / 1.3))

    if len(words) <= word_chunk_size:
        return [text]

    step = word_chunk_size - word_overlap
    step = max(1, step)

    windows: List[str] = []
    for i in range(0, len(words), step):
        window_words = words[i: i + word_chunk_size]
        if window_words:
            windows.append(" ".join(window_words))

    return windows


# ============================================================================
# Metadata inference helpers
# ============================================================================


def _extract_function_name(text: str) -> str:
    """Attempt to extract a function name from chunk text.

    Tries common patterns: headings, function signatures, identifiers
    followed by parentheses.

    Args:
        text: Chunk text.

    Returns:
        Extracted function name or "unknown".
    """
    # Pattern 1: Heading with function signature
    m = re.search(r"^#{1,4}\s+`?(\w+(?:\.\w+)*)`?\s*\([^)]*\)", text, re.MULTILINE)
    if m:
        return m.group(1) + "()"

    # Pattern 2: C/C++/Python function definition
    m = re.search(r"^\w[\w\s*&:<>,]*\s+(\w+)\s*\([^)]*\)", text, re.MULTILINE)
    if m:
        return m.group(1) + "()"

    # Pattern 3: Any identifier followed by parentheses on its own line
    m = re.search(r"(\w+)\s*\([^)]*\)\s*(?:{|;|$)", text, re.MULTILINE)
    if m:
        return m.group(1) + "()"

    return "unknown"


_CATEGORY_KEYWORDS: Dict[str, List[str]] = {
    "initialization": [
        "init", "open", "connect", "startup", "create", "initialize",
        "constructor", "setup", "configure", "begin",
    ],
    "capture": [
        "capture", "grab", "acquire", "snap", "image", "frame",
        "video", "record", "stream", "shot", "photo",
    ],
    "trigger": [
        "trigger", "signal", "event", "callback", "interrupt",
        "software_trigger", "hardware_trigger", "fire", "pulse",
    ],
    "config": [
        "set", "get", "param", "property", "attribute", "feature",
        "exposure", "gain", "whitebalance", "resolution", "fps",
        "roi", "readout", "register", "enum", "pixelformat",
    ],
    "transport": [
        "send", "receive", "transfer", "download", "upload",
        "transmit", "packet", "buffer", "gige", "usb", "ethernet",
    ],
    "utility": [
        "log", "error", "debug", "version", "info", "sleep",
        "wait", "convert", "save", "load", "free", "release",
        "close", "destroy", "dispose", "cleanup",
    ],
}


def _infer_category(text: str, source_file: str) -> str:
    """Infer the SDK category from chunk text and filename.

    Args:
        text: Chunk text.
        source_file: Source file path for additional hints.

    Returns:
        Category string (e.g. "initialization", "capture", "trigger").
    """
    text_lower = text.lower()
    file_lower = source_file.lower()

    scores: Dict[str, int] = {}

    for category, keywords in _CATEGORY_KEYWORDS.items():
        score = 0
        for kw in keywords:
            if kw in text_lower:
                score += 1
            if kw in file_lower:
                score += 2  # filename match gets higher weight
        scores[category] = score

    # Pick the category with the highest score
    if scores:
        best = max(scores, key=lambda k: scores[k])
        if scores[best] > 0:
            return best

    return "general"


# ============================================================================
# Helpers
# ============================================================================


def _safe_str(value: object) -> str:
    """Coerce value to str safely."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


def _safe_dict(value: object) -> Dict[str, object]:
    """Coerce value to dict safely."""
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    return {}
