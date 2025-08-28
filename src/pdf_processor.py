#!/usr/bin/env python3
"""
PDF Processor for extracting text, images, and tables from PDF documents.
Enhanced version with improved table extraction and text chunking.
"""
import os
import json
import logging
import io
import re
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import fitz  # PyMuPDF
import cv2
import numpy as np
from PIL import Image
import pytesseract
from pdf2image import convert_from_path
import pandas as pd
import camelot
import tabula

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PDFProcessor:
    """
    Comprehensive PDF processor that extracts text, images, and tables
    Enhanced with better table extraction and text processing
    """

    def __init__(self, pdf_path: str, output_dir: str = None):
        self.pdf_path = Path(pdf_path)
        self.output_dir = Path(output_dir) if output_dir else self.pdf_path.parent / "extracted"
        self.output_dir.mkdir(parents=True, exist_ok=True)

        if not self.pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {self.pdf_path}")

        self.doc = fitz.open(str(self.pdf_path))
        self.extracted_content = {
            'text': '',
            'pages': [],
            'images': [],
            'tables': [],
            'metadata': {}
        }

        logger.info(f"Initialized PDF processor for: {self.pdf_path}")
        logger.info(f"PDF has {len(self.doc)} pages")

    def extract_all_content(self) -> Dict[str, Any]:
        """Extract all content from PDF: text, images, and tables"""
        logger.info("Starting comprehensive PDF content extraction...")

        try:
            # Extract basic metadata
            self._extract_metadata()

            # Process each page
            for page_num in range(len(self.doc)):
                logger.info(f"Processing page {page_num + 1}/{len(self.doc)}")
                page_content = self._process_page(page_num)
                self.extracted_content['pages'].append(page_content)

                # Accumulate all text with better formatting
                if page_content['text']:
                    self.extracted_content['text'] += f"\n\n=== PAGE {page_num + 1} ===\n"
                    self.extracted_content['text'] += page_content['text']

                # Add image text if available
                if page_content['image_text']:
                    self.extracted_content['text'] += f"\n\n--- Images from Page {page_num + 1} ---\n"
                    self.extracted_content['text'] += page_content['image_text']

            # Extract tables using specialized tools
            self._extract_tables_camelot()
            self._extract_tables_tabula()

            # Save extracted content
            self._save_extracted_content()

            logger.info("PDF content extraction completed successfully")
            logger.info(f"Total text length: {len(self.extracted_content['text'])} characters")
            logger.info(f"Total tables found: {len(self.extracted_content['tables'])}")

            return self.extracted_content

        except Exception as e:
            logger.error(f"Error during PDF processing: {str(e)}")
            raise

    def _extract_metadata(self):
        """Extract PDF metadata"""
        try:
            metadata = self.doc.metadata
            self.extracted_content['metadata'] = {
                'title': metadata.get('title', ''),
                'author': metadata.get('author', ''),
                'subject': metadata.get('subject', ''),
                'creator': metadata.get('creator', ''),
                'producer': metadata.get('producer', ''),
                'creation_date': metadata.get('creationDate', ''),
                'mod_date': metadata.get('modDate', ''),
                'page_count': len(self.doc),
                'file_size': self.pdf_path.stat().st_size
            }
            logger.debug(f"Extracted metadata: {self.extracted_content['metadata']}")
        except Exception as e:
            logger.warning(f"Could not extract metadata: {str(e)}")

    def _process_page(self, page_num: int) -> Dict[str, Any]:
        """Process a single page to extract all content"""
        page = self.doc.load_page(page_num)
        page_content = {
            'page_number': page_num + 1,
            'text': '',
            'images': [],
            'has_images': False,
            'image_text': '',
            'blocks': []
        }

        try:
            # Extract direct text with better formatting
            text = page.get_text("text")
            if text.strip():
                # Clean and format the text
                cleaned_text = self._clean_extracted_text(text)
                page_content['text'] = cleaned_text
                logger.debug(f"Extracted {len(cleaned_text)} characters of direct text from page {page_num + 1}")

            # Extract text blocks with positioning info
            blocks = page.get_text("dict")
            page_content['blocks'] = self._process_text_blocks(blocks)

            # Extract images and OCR them
            image_list = page.get_images(full=True)
            if image_list:
                page_content['has_images'] = True
                logger.info(f"Found {len(image_list)} images on page {page_num + 1}")

                for img_index, img in enumerate(image_list):
                    image_content = self._extract_image_content(page, img, page_num, img_index)
                    if image_content:
                        page_content['images'].append(image_content)
                        if image_content['ocr_text']:
                            page_content['image_text'] += f"\n[Image {img_index + 1} OCR]: "
                            page_content['image_text'] += image_content['ocr_text']

            # If no direct text but has images, try full-page OCR
            if not page_content['text'] and not page_content['image_text']:
                logger.info(f"No direct text found on page {page_num + 1}, attempting full-page OCR")
                page_content['text'] = self._ocr_full_page(page_num)

            # Combine all text sources
            all_text = page_content['text']
            if page_content['image_text']:
                all_text += "\n" + page_content['image_text']
            page_content['combined_text'] = all_text

        except Exception as e:
            logger.error(f"Error processing page {page_num + 1}: {str(e)}")

        return page_content

    def _clean_extracted_text(self, text: str) -> str:
        """Clean and normalize extracted text"""
        if not text:
            return ""

        # Remove excessive whitespace while preserving structure
        text = re.sub(r'\n\s*\n\s*\n', '\n\n', text)  # Max 2 consecutive newlines
        text = re.sub(r'[ \t]+', ' ', text)  # Normalize spaces and tabs
        text = re.sub(r' +\n', '\n', text)  # Remove trailing spaces before newlines
        text = re.sub(r'\n +', '\n', text)  # Remove leading spaces after newlines

        return text.strip()

    def _process_text_blocks(self, blocks_dict: Dict) -> List[Dict]:
        """Process text blocks with positioning information"""
        blocks = []
        try:
            for block in blocks_dict.get("blocks", []):
                if "lines" in block:
                    block_text = ""
                    for line in block["lines"]:
                        for span in line.get("spans", []):
                            span_text = span.get("text", "")
                            if span_text:
                                block_text += span_text

                    if block_text.strip():
                        blocks.append({
                            'text': block_text.strip(),
                            'bbox': block.get('bbox', []),
                            'type': 'text'
                        })
        except Exception as e:
            logger.warning(f"Error processing text blocks: {str(e)}")

        return blocks

    def _extract_image_content(self, page, img, page_num: int, img_index: int) -> Optional[Dict]:
        """Extract and OCR content from an image in the PDF"""
        try:
            xref = img[0]
            pix = fitz.Pixmap(self.doc, xref)

            if pix.n - pix.alpha < 4:  # GRAY or RGB
                img_data = pix.tobytes("png")
                pil_image = Image.open(io.BytesIO(img_data))

                # Save image
                img_filename = f"page_{page_num + 1}_img_{img_index + 1}.png"
                img_path = self.output_dir / "images" / img_filename
                img_path.parent.mkdir(parents=True, exist_ok=True)
                pil_image.save(img_path)

                # OCR the image
                ocr_text = self._ocr_image(pil_image)

                pix = None  # Clean up

                return {
                    'filename': img_filename,
                    'path': str(img_path),
                    'page': page_num + 1,
                    'index': img_index + 1,
                    'ocr_text': ocr_text,
                    'size': pil_image.size
                }
            else:
                pix = None
                return None

        except Exception as e:
            logger.warning(f"Could not extract image {img_index + 1} from page {page_num + 1}: {str(e)}")
            return None

    def _ocr_image(self, image: Image.Image) -> str:
        """Perform OCR on an image with improved preprocessing"""
        try:
            # Convert to OpenCV format for preprocessing
            cv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

            # Enhanced preprocessing for better OCR accuracy
            gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)

            # Apply threshold to get image with only black and white
            _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            # Noise removal with better kernel
            kernel = np.ones((2, 2), np.uint8)
            opening = cv2.morphologyEx(thresh, cv2.MORPH_OPENING, kernel, iterations=1)

            # Dilate to make text thicker
            dilated = cv2.dilate(opening, kernel, iterations=1)

            # Convert back to PIL for tesseract
            processed_image = Image.fromarray(dilated)

            # OCR with optimized config for tables and structured text
            custom_config = r'--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz.,:-/% '
            text = pytesseract.image_to_string(processed_image, config=custom_config)

            return self._clean_extracted_text(text)

        except Exception as e:
            logger.warning(f"OCR failed: {str(e)}")
            return ""

    def _ocr_full_page(self, page_num: int) -> str:
        """Perform OCR on entire page (useful for scanned PDFs)"""
        try:
            # Convert PDF page to image with higher DPI for better OCR
            images = convert_from_path(
                str(self.pdf_path),
                first_page=page_num + 1,
                last_page=page_num + 1,
                dpi=300
            )

            if images:
                image = images[0]
                ocr_text = self._ocr_image(image)
                logger.info(f"OCR extracted {len(ocr_text)} characters from page {page_num + 1}")
                return ocr_text

        except Exception as e:
            logger.warning(f"Full-page OCR failed for page {page_num + 1}: {str(e)}")

        return ""

    def _extract_tables_camelot(self):
        """Extract tables using Camelot library with improved settings"""
        try:
            logger.info("Extracting tables with Camelot...")

            # Try lattice method first (for tables with clear borders)
            try:
                tables = camelot.read_pdf(str(self.pdf_path), pages='all', flavor='lattice',
                                          edge_tol=50, row_tol=10)
                for i, table in enumerate(tables):
                    if table.accuracy > 30:  # Even lower threshold
                        # Convert to readable text format
                        df = table.df

                        # Remove completely empty rows and columns
                        df = df.dropna(how='all').dropna(axis=1, how='all')

                        # Replace NaN with empty strings
                        df = df.fillna('')

                        if not df.empty:
                            table_text = f"Table {i + 1} from page {table.page} (Camelot Lattice - {table.accuracy:.1f}% accuracy):\n"

                            # Create better text representation with headers
                            for row_idx, row in df.iterrows():
                                row_data = []
                                for cell in row:
                                    cell_str = str(cell).strip()
                                    if cell_str and cell_str != 'nan':
                                        row_data.append(cell_str)

                                if row_data:  # Only add non-empty rows
                                    table_text += " | ".join(row_data) + "\n"

                            table_data = {
                                'method': 'camelot_lattice',
                                'page': table.page,
                                'index': i,
                                'accuracy': table.accuracy,
                                'data': df.to_dict('records'),
                                'shape': df.shape,
                                'text_content': table_text,  # Fixed field name
                                'raw_df': df
                            }

                            self.extracted_content['tables'].append(table_data)
                            logger.info(f"Extracted table with accuracy: {table.accuracy:.1f}%")
                            logger.debug(f"Table content preview: {table_text[:200]}...")

            except Exception as e:
                logger.warning(f"Camelot lattice method failed: {str(e)}")

            # Try stream method for borderless tables
            try:
                tables = camelot.read_pdf(str(self.pdf_path), pages='all', flavor='stream')
                for i, table in enumerate(tables):
                    if table.accuracy > 30:
                        df = table.df
                        df = df.dropna(how='all').dropna(axis=1, how='all')
                        df = df.fillna('')

                        if not df.empty:
                            table_text = f"Table {i + 1} from page {table.page} (Camelot Stream - {table.accuracy:.1f}% accuracy):\n"

                            for row_idx, row in df.iterrows():
                                row_data = []
                                for cell in row:
                                    cell_str = str(cell).strip()
                                    if cell_str and cell_str != 'nan':
                                        row_data.append(cell_str)

                                if row_data:
                                    table_text += " | ".join(row_data) + "\n"

                            table_data = {
                                'method': 'camelot_stream',
                                'page': table.page,
                                'index': i,
                                'accuracy': table.accuracy,
                                'data': df.to_dict('records'),
                                'shape': df.shape,
                                'text_content': table_text,  # Fixed field name
                                'raw_df': df
                            }

                            self.extracted_content['tables'].append(table_data)
                            logger.info(f"Extracted stream table with accuracy: {table.accuracy:.1f}%")

            except Exception as e:
                logger.warning(f"Camelot stream method failed: {str(e)}")

        except Exception as e:
            logger.warning(f"Camelot table extraction failed: {str(e)}")

    def _extract_tables_tabula(self):
        """Extract tables using Tabula library with improved settings"""
        try:
            logger.info("Extracting tables with Tabula...")

            # Extract all tables from all pages with better settings
            dfs = tabula.read_pdf(str(self.pdf_path), pages='all', multiple_tables=True,
                                  lattice=True, stream=True, guess=True)

            for i, df in enumerate(dfs):
                if not df.empty and df.shape[0] > 0:
                    # Clean the dataframe
                    df = df.dropna(how='all').dropna(axis=1, how='all')
                    df = df.fillna('')

                    if not df.empty:
                        table_text = f"Table {i + 1} (Tabula):\n"

                        for row_idx, row in df.iterrows():
                            row_data = []
                            for cell in row:
                                cell_str = str(cell).strip()
                                if cell_str and cell_str != 'nan':
                                    row_data.append(cell_str)

                            if row_data:
                                table_text += " | ".join(row_data) + "\n"

                        table_data = {
                            'method': 'tabula',
                            'page': 'unknown',
                            'index': i,
                            'data': df.to_dict('records'),
                            'shape': df.shape,
                            'text_content': table_text,  # Fixed field name
                            'raw_df': df
                        }
                        self.extracted_content['tables'].append(table_data)
                        logger.info(f"Extracted Tabula table with shape: {df.shape}")

        except Exception as e:
            logger.warning(f"Tabula table extraction failed: {str(e)}")

    def _save_extracted_content(self):
        """Save extracted content to JSON file"""
        try:
            output_file = self.output_dir / f"{self.pdf_path.stem}_extracted.json"

            # Create a serializable version (exclude raw dataframes)
            serializable_content = {
                'file_path': str(self.pdf_path),
                'extracted_at': str(pd.Timestamp.now()),
                'text': self.extracted_content['text'],
                'metadata': self.extracted_content['metadata'],
                'pages_count': len(self.extracted_content['pages']),
                'images_count': len(self.extracted_content['images']),
                'tables_count': len(self.extracted_content['tables']),
                'pages': [{k: v for k, v in page.items() if k != 'raw_df'}
                          for page in self.extracted_content['pages']],
                'tables': [{k: v for k, v in table.items() if k != 'raw_df'}
                           for table in self.extracted_content['tables']]
            }

            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(serializable_content, f, indent=2, ensure_ascii=False)

            logger.info(f"Extracted content saved to: {output_file}")

            # Also save just the text for easy access
            text_file = self.output_dir / f"{self.pdf_path.stem}_text.txt"
            with open(text_file, 'w', encoding='utf-8') as f:
                f.write(self.extracted_content['text'])

                # Add table content
                if self.extracted_content['tables']:
                    f.write(f"\n\n=== EXTRACTED TABLES ({len(self.extracted_content['tables'])}) ===\n")
                    for table in self.extracted_content['tables']:
                        f.write(f"\n{table.get('text_content', '')}\n")

            logger.info(f"Text content saved to: {text_file}")

        except Exception as e:
            logger.error(f"Failed to save extracted content: {str(e)}")

    def get_text_chunks(self, chunk_size: int = 400, overlap: int = 100) -> List[Dict[str, Any]]:
        """Split extracted text into chunks for RAG processing with improved chunking strategy"""
        if not self.extracted_content.get('text'):
            logger.warning("No extracted text available for chunking")
            return []

        chunks = []
        text = self.extracted_content['text']

        # Improved sentence-based chunking
        sentences = re.split(r'(?<=[.!?])\s+', text)

        current_chunk = ""
        chunk_id = 0

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            # Check if adding this sentence would exceed chunk size
            potential_chunk = current_chunk + " " + sentence if current_chunk else sentence

            if len(potential_chunk) > chunk_size and current_chunk:
                # Save current chunk
                chunks.append({
                    'id': chunk_id,
                    'text': current_chunk.strip(),
                    'source': str(self.pdf_path),
                    'page': 'multiple',
                    'chunk_size': len(current_chunk),
                    'type': 'text'
                })
                chunk_id += 1

                # Create overlap by taking last few words
                if overlap > 0:
                    words = current_chunk.split()
                    if len(words) > 10:
                        overlap_words = words[-min(10, len(words)):]  # Take last 10 words max
                        current_chunk = " ".join(overlap_words) + " " + sentence
                    else:
                        current_chunk = sentence
                else:
                    current_chunk = sentence
            else:
                current_chunk = potential_chunk

        # Add the last chunk
        if current_chunk.strip():
            chunks.append({
                'id': chunk_id,
                'text': current_chunk.strip(),
                'source': str(self.pdf_path),
                'page': 'multiple',
                'chunk_size': len(current_chunk),
                'type': 'text'
            })

        # FIXED: Add table content as separate chunks with full context
        for table in self.extracted_content['tables']:
            if table.get('text_content'):  # Use the correct field name
                table_chunk = {
                    'id': f"table_{len(chunks)}",
                    'text': table['text_content'],  # Use text_content instead of text
                    'source': str(self.pdf_path),
                    'page': table['page'],
                    'chunk_size': len(table['text_content']),
                    'type': 'table',
                    'method': table['method'],
                    'accuracy': table.get('accuracy', 'N/A')
                }
                chunks.append(table_chunk)
                logger.info(f"Added table chunk with {len(table['text_content'])} characters")

        logger.info(f"Created {len(chunks)} chunks from extracted content")
        logger.info(f"Text chunks: {len([c for c in chunks if c['type'] == 'text'])}")
        logger.info(f"Table chunks: {len([c for c in chunks if c['type'] == 'table'])}")

        return chunks

    def close(self):
        """Clean up resources"""
        if hasattr(self, 'doc') and self.doc:
            self.doc.close()
            logger.info("PDF document closed")
