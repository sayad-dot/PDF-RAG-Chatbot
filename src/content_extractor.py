#!/usr/bin/env python3
"""
Content extractor utilities for the PDF RAG Chatbot.
Takes raw extracted text and tables and produces structured pieces:
- headings
- key/value pairs
- QA pairs (simple heuristic)
- tables -> text
"""
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import re
import logging

# import helper functions
from utils.helpers import clean_text

logger = logging.getLogger(__name__)


class ContentExtractor:
    def __init__(self, text: str = "", tables: Optional[List[Dict[str, Any]]] = None):
        """
        Args:
            text: The combined document text (string)
            tables: List of tables (each table is a dict, e.g. from PDFProcessor)
        """
        self.raw_text = text or ""
        self.tables = tables or []

    # -------------------------
    # Headings extraction
    # -------------------------
    def extract_headings(self, min_length: int = 3, uppercase_ratio: float = 0.6) -> List[Dict[str, Any]]:
        """
        Heuristic extraction of headings:
        - lines that are short and mostly uppercase
        - lines that end with ':' (like 'Abstract:')
        Returns list of {"heading": str, "level": int, "line_no": int}
        """
        lines = [ln.strip() for ln in self.raw_text.splitlines() if ln.strip()]
        headings = []
        for i, ln in enumerate(lines):
            if len(ln) < min_length:
                continue
            # uppercase ratio
            letters = [c for c in ln if c.isalpha()]
            up_ratio = (sum(1 for c in letters if c.isupper()) / len(letters)) if letters else 0
            # colon or uppercase heuristics
            if ln.endswith(":") or up_ratio >= uppercase_ratio or (ln.isupper() and len(ln) < 80):
                headings.append({"heading": ln.rstrip(":"), "level": 1, "line_no": i})
        return headings

    # -------------------------
    # Key : Value extraction
    # -------------------------
    def extract_key_values(self, max_kv_per_line: int = 5) -> List[Tuple[str, str]]:
        """
        Simple regex-based key: value extraction.
        Returns list of (key, value).
        """
        kvs: List[Tuple[str, str]] = []
        # match patterns like "Key: Value" or "Key - Value"
        pattern = re.compile(r"^\s*([A-Za-z0-9 \-_/&\(\)]+?)\s*[:\-]\s*(.+)$")
        for ln in self.raw_text.splitlines():
            ln = ln.strip()
            if not ln or len(ln.split()) > 200:
                continue
            m = pattern.match(ln)
            if m:
                key = clean_text(m.group(1))
                val = clean_text(m.group(2))
                if key and val:
                    kvs.append((key, val))
                    if len(kvs) >= max_kv_per_line:
                        break
        return kvs

    # -------------------------
    # QA pair extraction (heuristic)
    # -------------------------
    def extract_qa(self, window_sentences: int = 2) -> List[Dict[str, str]]:
        """
        Heuristic: find sentences that are questions and take the following sentence(s) as the answer.
        Returns list of {"question": q, "answer": a}
        """
        text = clean_text(self.raw_text)
        # split into sentences (naive)
        sents = re.split(r'(?<=[?.!])\s+', text)
        qa_pairs = []
        for i, s in enumerate(sents):
            if s.strip().endswith("?"):
                # build answer from next N sentences
                ans = " ".join(sents[i + 1 : i + 1 + window_sentences]).strip()
                if ans:
                    qa_pairs.append({"question": s.strip(), "answer": ans})
        return qa_pairs

    # -------------------------
    # Tables -> text conversion
    # -------------------------
    def tables_to_text(self, max_cell_chars: int = 200) -> List[Dict[str, Any]]:
        """
        Convert table dicts to textual representation.
        Expects each table to contain 'data' (list of records) or 'df' (pandas DataFrame)
        """
        results: List[Dict[str, Any]] = []
        for t_idx, table in enumerate(self.tables):
            try:
                # If table has 'data' as list of dicts
                if isinstance(table.get("data"), list):
                    rows = table["data"]
                    # convert rows to strings with limited length
                    content_lines = []
                    for r in rows:
                        if isinstance(r, dict):
                            cells = [str(v)[:max_cell_chars].replace("\n", " ") for v in r.values()]
                            content_lines.append(" | ".join(cells))
                        else:
                            content_lines.append(str(r)[:max_cell_chars])
                    table_text = "\n".join(content_lines)
                # If table includes a pandas DataFrame
                elif "df" in table and hasattr(table["df"], "to_string"):
                    df = table["df"]
                    table_text = df.to_string(index=False)
                else:
                    # fallback: stringify
                    table_text = str(table.get("data") or table)
                results.append(
                    {
                        "table_index": t_idx,
                        "page": table.get("page"),
                        "method": table.get("method"),
                        "text": clean_text(table_text),
                    }
                )
            except Exception as e:
                logger.debug("tables_to_text error for table %s: %s", t_idx, e)
        return results

    # -------------------------
    # High-level document sectioning
    # -------------------------
    def sectionize(self, heading_gap_lines: int = 30) -> List[Dict[str, Any]]:
        """
        Naive section splitter: uses extracted headings to segment the document into sections.
        Returns list of {"heading": h, "start_line": x, "end_line": y, "content": text}
        """
        lines = [ln for ln in self.raw_text.splitlines()]
        headings = self.extract_headings()
        sections: List[Dict[str, Any]] = []

        if not headings:
            return [{"heading": "document", "start_line": 0, "end_line": len(lines), "content": self.raw_text}]

        # map line numbers to headings (already returned as line_no)
        for idx, h in enumerate(headings):
            start = h["line_no"]
            end = headings[idx + 1]["line_no"] if idx + 1 < len(headings) else len(lines)
            content = "\n".join(lines[start:end]).strip()
            sections.append({"heading": h["heading"], "start_line": start, "end_line": end, "content": content})
        return sections

    # -------------------------
    # Export summary
    # -------------------------
    def as_dict(self) -> Dict[str, Any]:
        """
        Return a combined structured representation:
        {
           "headings": [...],
           "key_values": [...],
           "qa": [...],
           "tables": [...],
           "sections": [...]
        }
        """
        try:
            headings = self.extract_headings()
            kv = self.extract_key_values()
            qa = self.extract_qa()
            tables = self.tables_to_text()
            sections = self.sectionize()
            return {"headings": headings, "key_values": kv, "qa": qa, "tables": tables, "sections": sections}
        except Exception as e:
            logger.error("ContentExtractor.as_dict error: %s", e)
            return {}
