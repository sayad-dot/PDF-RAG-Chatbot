#!/usr/bin/env python3
"""
Helper utilities for the PDF RAG Chatbot system
"""
import os
import json
import logging
import hashlib
import re
from pathlib import Path
from typing import List, Dict, Any, Optional, Union, Tuple
from datetime import datetime

# Optional imports (used if available)
try:
    import fitz  # PyMuPDF
except Exception:
    fitz = None

try:
    import pandas as pd
except Exception:
    pd = None

logger = logging.getLogger(__name__)


def setup_logging(log_level: str = "INFO", log_file: Optional[Union[str, Path]] = None) -> None:
    """
    Configure root logging for the project.

    Args:
        log_level: "DEBUG", "INFO", ...
        log_file: Optional file path to write logs.
    """
    handlers = [logging.StreamHandler()]
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(str(log_file), encoding="utf-8"))

    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=handlers,
    )


def ensure_dir(path: Union[str, Path]) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def create_file_hash(file_path: Union[str, Path], chunk_size: int = 4096) -> str:
    """
    Create an md5 hash for a file. Useful for change detection.
    """
    file_path = Path(file_path)
    h = hashlib.md5()
    try:
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(chunk_size), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception as e:
        logger.error("create_file_hash error: %s", e)
        return ""


def safe_json_load(file_path: Union[str, Path]) -> Optional[Dict[str, Any]]:
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.debug("safe_json_load failed for %s : %s", file_path, e)
        return None


def safe_json_save(data: Dict[str, Any], file_path: Union[str, Path]) -> bool:
    try:
        file_path = Path(file_path)
        ensure_dir(file_path.parent)
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        return True
    except Exception as e:
        logger.error("safe_json_save failed: %s", e)
        return False


def clean_text(text: Optional[str]) -> str:
    """
    Normalize and clean text: collapse whitespace, remove non-printables,
    keep basic punctuation.
    """
    if not text:
        return ""
    # remove non-printable
    text = "".join(ch for ch in text if ord(ch) >= 32 or ch in ("\n", "\t"))
    # normalize newlines and spaces
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # remove weird characters but keep punctuation
    text = re.sub(r"[^\w\s\.\,\!\?\:\;\-\(\)\"\'\/\n]", " ", text)
    text = " ".join(text.split())
    return text.strip()


def chunk_text_by_sentences(
    text: str, max_chunk_size: int = 500, overlap: int = 50
) -> List[str]:
    """
    Split text into chunks of approximately max_chunk_size characters, trying to break
    on sentence boundaries. Provide overlap characters between chunks.
    """
    if not text:
        return []

    # simple sentence splitter
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: List[str] = []
    current = ""

    for s in sentences:
        if not s.strip():
            continue
        if len(current) + len(s) + 1 <= max_chunk_size:
            current = (current + " " + s).strip() if current else s.strip()
        else:
            if current:
                chunks.append(current.strip())
            # build next chunk with overlap
            if overlap and len(chunks) > 0:
                tail = chunks[-1][-overlap:]
                current = (tail + " " + s).strip()
            else:
                current = s.strip()
            # if sentence alone is too long, break it by words
            if len(current) > max_chunk_size:
                words = current.split()
                temp = ""
                new_chunks = []
                for w in words:
                    if len(temp) + len(w) + 1 > max_chunk_size:
                        if temp:
                            new_chunks.append(temp.strip())
                        temp = w
                    else:
                        temp = (temp + " " + w).strip() if temp else w
                if temp:
                    new_chunks.append(temp.strip())
                # append all new_chunks except keep last in current
                if new_chunks:
                    chunks.extend(new_chunks[:-1])
                    current = new_chunks[-1]
    if current:
        chunks.append(current.strip())
    return chunks


def format_file_size(size_bytes: int) -> str:
    if size_bytes == 0:
        return "0B"
    size_name = ("B", "KB", "MB", "GB", "TB")
    i = int((len(str(int(size_bytes))) - 1) / 3)
    p = 1024 ** i
    s = round(size_bytes / p, 2)
    return f"{s} {size_name[i]}"


def get_file_info(file_path: Union[str, Path]) -> Dict[str, Any]:
    p = Path(file_path)
    if not p.exists():
        return {"exists": False, "error": "File not found"}
    st = p.stat()
    return {
        "exists": True,
        "path": str(p.resolve()),
        "name": p.name,
        "stem": p.stem,
        "suffix": p.suffix,
        "size_bytes": st.st_size,
        "size_human": format_file_size(st.st_size),
        "created": datetime.fromtimestamp(st.st_ctime).isoformat(),
        "modified": datetime.fromtimestamp(st.st_mtime).isoformat(),
        "hash": create_file_hash(p),
    }


def validate_pdf_file(file_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Try to open the PDF with PyMuPDF (if available) to get page count and metadata.
    """
    p = Path(file_path)
    result = {"valid": False, "errors": [], "file_info": get_file_info(p)}
    if not p.exists():
        result["errors"].append("File does not exist")
        return result
    if p.suffix.lower() != ".pdf":
        result["errors"].append("File extension is not .pdf")
    if fitz is None:
        # Can't validate fully without PyMuPDF
        result["warnings"] = ["PyMuPDF (fitz) not available; limited validation"]
        result["valid"] = True
        return result
    try:
        doc = fitz.open(str(p))
        result["pdf_info"] = {
            "pages": len(doc),
            "metadata": doc.metadata,
            "is_encrypted": doc.is_encrypted,
            "needs_pass": doc.needs_pass,
        }
        doc.close()
        if result["pdf_info"].get("needs_pass"):
            result["errors"].append("PDF requires a password")
        result["valid"] = len(result["errors"]) == 0
    except Exception as e:
        result["errors"].append(f"Failed to open PDF: {e}")
    return result


def save_chunks(chunks: List[Dict[str, Any]], out_path: Union[str, Path]) -> bool:
    """
    Save list of chunk dicts to a JSON file.
    """
    try:
        out_path = Path(out_path)
        ensure_dir(out_path.parent)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)
        return True
    except Exception as e:
        logger.error("save_chunks failed: %s", e)
        return False


def load_chunks(path: Union[str, Path]) -> Optional[List[Dict[str, Any]]]:
    p = Path(path)
    if not p.exists():
        return None
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.error("load_chunks failed: %s", e)
        return None
