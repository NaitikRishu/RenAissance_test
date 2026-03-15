from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import csv
import json
import re
import unicodedata
import xml.etree.ElementTree as ET
import zipfile

import fitz
import numpy as np
import pandas as pd
from PIL import Image
from rapidfuzz.distance import Levenshtein
from rapidfuzz import fuzz, process


W_NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
PAGE_MARKER_RE = re.compile(r"PDF\s*p\s*(\d+)", re.IGNORECASE)
TOKEN_RE = re.compile(r"[a-zñ]+", re.IGNORECASE)


@dataclass
class ParsedTranscription:
    notes: str
    pages: dict[int, str]
    raw_text: str


def project_root() -> Path:
    return Path(__file__).resolve().parent


def clean_data_root() -> Path:
    return project_root() / "data"


def model_dir(name: str) -> Path:
    return project_root() / "models" / name


def pdf_dir() -> Path:
    return clean_data_root() / "print_pdfs"


def transcription_dir() -> Path:
    return clean_data_root() / "print_transcriptions"


def strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def file_key(path: Path) -> str:
    name = path.stem.lower()
    name = strip_accents(name)
    name = name.replace(" transcription", "")
    name = re.sub(r"[^a-z0-9]+", " ", name)
    return " ".join(name.split())


def match_source_pairs() -> list[dict[str, Path]]:
    pdf_map = {file_key(path): path for path in sorted(pdf_dir().glob("*.pdf"))}
    transcription_map = {
        file_key(path): path for path in sorted(transcription_dir().glob("*.docx"))
    }
    pairs = []
    for key, pdf_path in pdf_map.items():
        transcription_path = transcription_map.get(key)
        if transcription_path is None:
            continue
        pairs.append(
            {
                "key": key,
                "pdf_path": pdf_path,
                "transcription_path": transcription_path,
            }
        )
    return pairs


def read_docx_text(docx_path: Path) -> str:
    with zipfile.ZipFile(docx_path) as zf:
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)

    paragraphs = []
    for para in root.findall(".//w:body/w:p", W_NS):
        parts = []
        for node in para.iter():
            tag = node.tag.rsplit("}", 1)[-1]
            if tag == "t" and node.text:
                parts.append(node.text)
            elif tag == "tab":
                parts.append("\t")
            elif tag == "br":
                parts.append("\n")
        paragraph_text = "".join(parts).strip()
        if paragraph_text:
            paragraphs.append(paragraph_text)
    return "\n\n".join(paragraphs)


def parse_transcription(docx_path: Path) -> ParsedTranscription:
    raw_text = read_docx_text(docx_path)
    pages: dict[int, list[str]] = defaultdict(list)
    notes_chunks = []
    current_page = None

    for block in raw_text.split("\n\n"):
        marker = PAGE_MARKER_RE.search(block)
        if marker:
            current_page = int(marker.group(1))
            continue
        if current_page is None:
            notes_chunks.append(block)
        else:
            pages[current_page].append(block)

    merged_pages = {
        page_num: "\n\n".join(chunks).strip()
        for page_num, chunks in sorted(pages.items())
        if "\n\n".join(chunks).strip()
    }
    return ParsedTranscription(
        notes="\n\n".join(notes_chunks).strip(),
        pages=merged_pages,
        raw_text=raw_text,
    )


def build_ground_truth() -> dict[str, dict[str, object]]:
    ground_truth = {}
    for pair in match_source_pairs():
        parsed = parse_transcription(pair["transcription_path"])
        ground_truth[pair["pdf_path"].name] = {
            "pdf_path": str(pair["pdf_path"]),
            "transcription_path": str(pair["transcription_path"]),
            "notes": parsed.notes,
            "pages": parsed.pages,
        }
    return ground_truth


def save_ground_truth_json(output_path: Path | None = None) -> Path:
    if output_path is None:
        output_path = project_root() / "artifacts" / "ground_truth_pages.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(build_ground_truth(), indent=2, ensure_ascii=False))
    return output_path


def normalize_ocr_text(text: str) -> str:
    text = text.lower().replace("\r", "\n")
    text = text.replace("ſ", "s").replace("ç", "z")
    text = text.replace("ñ", "__ENYE__")
    text = strip_accents(text).replace("__ENYE__", "ñ")
    text = re.sub(r"[•■◆◦·]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def levenshtein(seq1, seq2) -> int:
    return Levenshtein.distance(seq1, seq2)


def cer(reference: str, hypothesis: str) -> float:
    ref = normalize_ocr_text(reference)
    hyp = normalize_ocr_text(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return levenshtein(list(ref), list(hyp)) / len(ref)


def wer(reference: str, hypothesis: str) -> float:
    ref = normalize_ocr_text(reference).split()
    hyp = normalize_ocr_text(hypothesis).split()
    if not ref:
        return 0.0 if not hyp else 1.0
    return levenshtein(ref, hyp) / len(ref)


def render_pdf_page(pdf_path: Path, page_num: int, zoom: float = 2.0) -> Image.Image:
    doc = fitz.open(pdf_path)
    page = doc[page_num - 1]
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    return Image.open(BytesIO(pix.tobytes("png"))).convert("RGB")


def pil_to_gray_array(image: Image.Image) -> np.ndarray:
    return np.array(image.convert("L"))


def detect_main_text_region(
    image: Image.Image,
    threshold: int = 210,
    row_frac: float = 0.08,
    col_frac: float = 0.08,
    pad: int = 24,
) -> tuple[int, int, int, int]:
    gray = pil_to_gray_array(image)
    ink = gray < threshold
    row_density = ink.mean(axis=1)
    col_density = ink.mean(axis=0)

    row_idx = np.where(row_density > row_density.max() * row_frac)[0]
    col_idx = np.where(col_density > col_density.max() * col_frac)[0]

    if len(row_idx) == 0 or len(col_idx) == 0:
        return (0, 0, image.width, image.height)

    top = max(int(row_idx[0]) - pad, 0)
    bottom = min(int(row_idx[-1]) + pad, image.height)
    left = max(int(col_idx[0]) - pad, 0)
    right = min(int(col_idx[-1]) + pad, image.width)
    return (left, top, right, bottom)


def crop_main_text_region(image: Image.Image, **kwargs) -> Image.Image:
    return image.crop(detect_main_text_region(image, **kwargs))


def segment_text_lines(
    image: Image.Image,
    threshold: int = 210,
    min_height: int = 12,
    min_gap: int = 8,
    pad_y: int = 8,
    pad_x: int = 12,
) -> list[Image.Image]:
    gray = pil_to_gray_array(image)
    ink = gray < threshold
    row_density = ink.mean(axis=1)
    active_rows = row_density > max(row_density.max() * 0.18, 0.01)

    segments: list[tuple[int, int]] = []
    start = None
    for idx, active in enumerate(active_rows):
        if active and start is None:
            start = idx
        elif not active and start is not None:
            if idx - start >= min_height:
                segments.append((start, idx))
            start = None
    if start is not None and len(active_rows) - start >= min_height:
        segments.append((start, len(active_rows)))

    merged: list[list[int]] = []
    for seg_start, seg_end in segments:
        if merged and seg_start - merged[-1][1] <= min_gap:
            merged[-1][1] = seg_end
        else:
            merged.append([seg_start, seg_end])

    line_images = []
    for seg_start, seg_end in merged:
        band = ink[max(seg_start - pad_y, 0) : min(seg_end + pad_y, ink.shape[0]), :]
        col_density = band.mean(axis=0)
        cols = np.where(col_density > max(col_density.max() * 0.1, 0.01))[0]
        if len(cols) == 0:
            continue
        left = max(int(cols[0]) - pad_x, 0)
        right = min(int(cols[-1]) + pad_x, image.width)
        top = max(seg_start - pad_y, 0)
        bottom = min(seg_end + pad_y, image.height)
        line = image.crop((left, top, right, bottom))
        if line.width > 20 and line.height > 10:
            line_images.append(line)
    return line_images


def split_reference_lines(reference_text: str) -> list[str]:
    lines = []
    for raw_line in reference_text.splitlines():
        cleaned = re.sub(r"\s+", " ", raw_line).strip()
        if cleaned:
            lines.append(cleaned)
    return lines


def extract_line_training_pairs(
    pdf_path: Path,
    page_num: int,
    reference_text: str,
    zoom: float = 2.0,
) -> dict[str, object]:
    page_image = render_pdf_page(pdf_path, page_num, zoom=zoom)
    crop_box = detect_main_text_region(page_image)
    cropped = page_image.crop(crop_box)
    image_lines = segment_text_lines(cropped)
    reference_lines = split_reference_lines(reference_text)

    paired_count = min(len(image_lines), len(reference_lines))
    pairs = [
        {
            "line_index": idx,
            "image": image_lines[idx],
            "text": reference_lines[idx],
        }
        for idx in range(paired_count)
    ]
    return {
        "pdf_path": pdf_path,
        "page_num": page_num,
        "crop_box": crop_box,
        "num_image_lines": len(image_lines),
        "num_reference_lines": len(reference_lines),
        "paired_count": paired_count,
        "pairs": pairs,
    }


def build_line_level_dataset(
    ground_truth: dict[str, dict[str, object]] | None = None,
    page_specs: list[dict[str, object]] | None = None,
    zoom: float = 2.0,
) -> pd.DataFrame:
    if ground_truth is None:
        ground_truth = build_ground_truth()

    if page_specs is None:
        page_specs = []
        for document, record in sorted(ground_truth.items()):
            for page_num, reference in record["pages"].items():
                page_specs.append(
                    {
                        "document": document,
                        "pdf_path": record["pdf_path"],
                        "page_num": page_num,
                        "reference": reference,
                    }
                )

    rows = []
    for spec in page_specs:
        pdf_path = Path(spec["pdf_path"])
        page_num = int(spec["page_num"])
        reference = str(spec["reference"])
        extracted = extract_line_training_pairs(pdf_path, page_num, reference, zoom=zoom)
        for pair in extracted["pairs"]:
            rows.append(
                {
                    "document": pdf_path.name,
                    "page": page_num,
                    "line_index": pair["line_index"],
                    "text": pair["text"],
                    "image": pair["image"],
                    "num_image_lines": extracted["num_image_lines"],
                    "num_reference_lines": extracted["num_reference_lines"],
                    "paired_count": extracted["paired_count"],
                }
            )
    return pd.DataFrame(rows)


def export_line_dataset(
    output_dir: Path,
    ground_truth: dict[str, dict[str, object]] | None = None,
    page_specs: list[dict[str, object]] | None = None,
    zoom: float = 2.0,
) -> tuple[pd.DataFrame, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir = output_dir / "line_images"
    images_dir.mkdir(parents=True, exist_ok=True)

    df = build_line_level_dataset(
        ground_truth=ground_truth,
        page_specs=page_specs,
        zoom=zoom,
    )

    manifest_rows = []
    for row in df.to_dict("records"):
        image_name = (
            f"{Path(row['document']).stem.replace(' ', '_')}"
            f"_p{int(row['page']):03d}"
            f"_l{int(row['line_index']):03d}.png"
        )
        image_path = images_dir / image_name
        row["image"].save(image_path)
        manifest_rows.append(
            {
                "document": row["document"],
                "page": row["page"],
                "line_index": row["line_index"],
                "text": row["text"],
                "image_path": str(image_path),
                "num_image_lines": row["num_image_lines"],
                "num_reference_lines": row["num_reference_lines"],
                "paired_count": row["paired_count"],
            }
        )

    manifest_path = output_dir / "line_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0].keys()) if manifest_rows else [
            "document",
            "page",
            "line_index",
            "text",
            "image_path",
            "num_image_lines",
            "num_reference_lines",
            "paired_count",
        ])
        writer.writeheader()
        writer.writerows(manifest_rows)

    exported_df = pd.DataFrame(manifest_rows)
    return exported_df, manifest_path


def extract_pdf_text_page(pdf_path: Path, page_num: int) -> str:
    doc = fitz.open(pdf_path)
    return doc[page_num - 1].get_text("text")


def extract_pdf_text_layer(pdf_path: Path) -> dict[int, str]:
    doc = fitz.open(pdf_path)
    return {page_num + 1: page.get_text("text") for page_num, page in enumerate(doc)}


def clean_text_layer_output(text: str) -> str:
    text = text.replace("~", " ")
    text = re.sub(r"[•■◆◦·]+", " ", text)
    text = re.sub(r"(?m)^\s*[-.:,'`]+\s*$", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def build_lexicon(ground_truth: dict[str, dict[str, object]], min_count: int = 1) -> set[str]:
    counter = Counter()
    for record in ground_truth.values():
        for text in record["pages"].values():
            counter.update(TOKEN_RE.findall(normalize_ocr_text(text)))
    return {token for token, count in counter.items() if count >= min_count}


def correct_text_with_lexicon(
    text: str,
    lexicon: set[str],
    min_token_len: int = 4,
    score_cutoff: int = 88,
) -> str:
    if not lexicon:
        return text

    words = re.findall(r"\w+|\W+", text, flags=re.UNICODE)
    lexicon_list = sorted(lexicon)
    lexicon_buckets: dict[tuple[str, int], list[str]] = defaultdict(list)
    for token in lexicon:
        if token:
            lexicon_buckets[(token[0], len(token))].append(token)

    corrected = []
    cache: dict[str, str] = {}
    for piece in words:
        if not re.fullmatch(r"\w+", piece):
            corrected.append(piece)
            continue

        normalized_piece = normalize_ocr_text(piece)
        if normalized_piece in cache:
            corrected.append(cache[normalized_piece])
            continue
        if len(normalized_piece) < min_token_len or normalized_piece in lexicon:
            cache[normalized_piece] = piece
            corrected.append(piece)
            continue

        candidate_pool = []
        first_char = normalized_piece[0] if normalized_piece else ""
        for length in range(max(min_token_len, len(normalized_piece) - 1), len(normalized_piece) + 2):
            candidate_pool.extend(lexicon_buckets.get((first_char, length), []))
        if not candidate_pool:
            cache[normalized_piece] = piece
            corrected.append(piece)
            continue

        match = process.extractOne(
            normalized_piece,
            candidate_pool,
            scorer=fuzz.ratio,
            score_cutoff=score_cutoff,
        )
        if match is None:
            cache[normalized_piece] = piece
            corrected.append(piece)
        else:
            cache[normalized_piece] = match[0]
            corrected.append(match[0])
    return "".join(corrected)


def build_llm_cleanup_prompt(raw_ocr: str, notes: str) -> str:
    return f"""You are correcting OCR output from a seventeenth-century Spanish printed source.

Constraints:
- Preserve original historical spelling when plausible.
- Do not modernize vocabulary unless the source notes explicitly justify it.
- Ignore accent inconsistencies except when they change the underlying letter.
- Treat long-s / f confusion carefully.
- Treat u/v interchange carefully.
- Keep line-break hyphenation conservative.

Transcription notes:
{notes}

OCR text:
{raw_ocr}

Return only the corrected transcription text."""


def load_trocr_components(model_name: str | Path | None = None):
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    if model_name is None:
        local_dir = model_dir("trocr-base-printed")
        model_name = local_dir if local_dir.exists() else "microsoft/trocr-base-printed"
    processor = TrOCRProcessor.from_pretrained(model_name)
    model = VisionEncoderDecoderModel.from_pretrained(model_name)
    return processor, model


def ocr_lines_with_trocr(
    line_images: list[Image.Image],
    processor,
    model,
    max_new_tokens: int = 48,
    batch_size: int = 8,
) -> str:
    lines = []
    for start in range(0, len(line_images), batch_size):
        batch = line_images[start : start + batch_size]
        pixel_values = processor(images=batch, return_tensors="pt").pixel_values
        generated_ids = model.generate(pixel_values, max_new_tokens=max_new_tokens)
        batch_text = processor.batch_decode(generated_ids, skip_special_tokens=True)
        lines.extend(text.strip() for text in batch_text)
    return "\n".join(line for line in lines if line)


def load_flan_components(model_name: str | Path | None = None):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    if model_name is None:
        local_dir = model_dir("flan-t5-small")
        model_name = local_dir if local_dir.exists() else "google/flan-t5-small"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return tokenizer, model


def cleanup_with_flan(
    raw_ocr: str,
    notes: str,
    tokenizer,
    model,
    max_new_tokens: int = 256,
) -> str:
    prompt = build_llm_cleanup_prompt(raw_ocr, notes)
    encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
    outputs = model.generate(**encoded, max_new_tokens=max_new_tokens)
    return tokenizer.decode(outputs[0], skip_special_tokens=True).strip()


def run_transformer_pipeline_on_pages(
    page_specs: list[dict[str, object]],
    trocr_processor,
    trocr_model,
    flan_tokenizer=None,
    flan_model=None,
    zoom: float = 2.0,
) -> pd.DataFrame:
    rows = []
    for spec in page_specs:
        pdf_path = Path(spec["pdf_path"])
        page_num = int(spec["page_num"])
        reference = str(spec["reference"])
        notes = str(spec.get("notes", ""))

        image = render_pdf_page(pdf_path, page_num, zoom=zoom)
        crop_box = detect_main_text_region(image)
        cropped = image.crop(crop_box)
        line_images = segment_text_lines(cropped)
        trocr_text = ocr_lines_with_trocr(line_images, trocr_processor, trocr_model)
        llm_text = (
            cleanup_with_flan(trocr_text, notes, flan_tokenizer, flan_model)
            if flan_tokenizer is not None and flan_model is not None
            else trocr_text
        )

        rows.append(
            {
                "document": pdf_path.name,
                "page": page_num,
                "crop_box": crop_box,
                "num_lines": len(line_images),
                "trocr_cer": cer(reference, trocr_text),
                "trocr_wer": wer(reference, trocr_text),
                "llm_cer": cer(reference, llm_text),
                "llm_wer": wer(reference, llm_text),
                "trocr_text": trocr_text,
                "llm_text": llm_text,
            }
        )
    return pd.DataFrame(rows)


def summarize_line_dataset(manifest_df: pd.DataFrame) -> pd.DataFrame:
    if manifest_df.empty:
        return pd.DataFrame()
    return (
        manifest_df.groupby("document")
        .agg(
            pages=("page", "nunique"),
            lines=("line_index", "count"),
        )
        .reset_index()
    )


def evaluate_baseline_and_lexicon(
    ground_truth: dict[str, dict[str, object]] | None = None,
    apply_lexicon: bool = False,
) -> pd.DataFrame:
    if ground_truth is None:
        ground_truth = build_ground_truth()

    lexicon = build_lexicon(ground_truth) if apply_lexicon else set()
    rows = []
    for pdf_name, record in ground_truth.items():
        pdf_path = Path(record["pdf_path"])
        for page_num, reference in record["pages"].items():
            raw_text = extract_pdf_text_page(pdf_path, page_num)
            cleaned_text = clean_text_layer_output(raw_text)
            lexicon_text = (
                correct_text_with_lexicon(cleaned_text, lexicon)
                if apply_lexicon
                else cleaned_text
            )
            rows.append(
                {
                    "document": pdf_name,
                    "page": page_num,
                    "baseline_chars": len(raw_text),
                    "baseline_cer": cer(reference, raw_text),
                    "baseline_wer": wer(reference, raw_text),
                    "clean_cer": cer(reference, cleaned_text),
                    "clean_wer": wer(reference, cleaned_text),
                    "lexicon_cer": cer(reference, lexicon_text),
                    "lexicon_wer": wer(reference, lexicon_text),
                }
            )

    df = pd.DataFrame(rows).sort_values(["document", "page"]).reset_index(drop=True)
    return df


def summarize_metrics(df: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "baseline_cer",
        "baseline_wer",
        "clean_cer",
        "clean_wer",
        "lexicon_cer",
        "lexicon_wer",
    ]
    return df[metrics].mean().to_frame(name="mean").T
