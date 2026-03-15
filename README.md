# RenAIssance Test I

This repository contains my screening-task submission for the printed-text OCR track of the RenAIssance project. The task asks for three things at once: isolate the main printed text on the page, recognize it with a modern OCR architecture, and use an LLM or VLM only as a late-stage correction step. I structured the submission around that exact requirement.

## Submission At a Glance

| Item | Choice in this submission | Why it fits the test |
| --- | --- | --- |
| Historical material | 17th-century Spanish printed sources | Matches the printed-text track directly |
| OCR backbone | `TrOCR` (`microsoft/trocr-base-printed`) | Satisfies the transformer-model requirement |
| Layout handling | Projection-based main-text detection and line segmentation | Helps ignore ornaments and non-main-text content |
| Late-stage correction | `FLAN-T5-small` cleanup pass | Keeps the language model in the post-processing role requested by the prompt |
| Evaluation | `CER` and `WER` | Standard and defensible for historical OCR |
| Extension work | Line-level dataset export + fine-tuning script | Shows the model-adaptation path beyond pure inference |

## What This Submission Shows

The notebook is not just a model demo. It is an end-to-end OCR experiment for difficult historical print. In particular, it shows that:

- a full printed-source pipeline can be built from the provided PDFs and transcriptions
- main-text extraction can be handled before recognition rather than trusting raw page OCR
- a transformer recognizer can be run line by line on the extracted text regions
- an LLM can be integrated as a late correction layer rather than as the primary recognizer
- the real bottleneck is domain adaptation: an off-the-shelf printed-text model is not enough for early modern Spanish print

That last point matters. Even where the transformer model does not beat the embedded PDF text layer, the experiment is still useful because it identifies exactly where further work should go: fine-tuning, better layout handling, and stronger historically constrained post-processing.

## Pipeline Overview

| Stage | Input | Method | Output |
| --- | --- | --- | --- |
| Ground-truth parsing | Provided `.docx` transcriptions | Parse `PDF pN` markers into page-level references | Page-level supervision |
| Page rendering | Source PDFs | Render page images from the scanned PDFs | Page bitmaps for OCR |
| Main-text detection | Page images | Thresholding + projection-based crop | Main text block only |
| Line segmentation | Cropped text block | Horizontal projection + segment merging | Ordered line images |
| OCR | Line images | `TrOCR` line-by-line recognition | Page transcription |
| Cleanup | OCR text + notes | `FLAN-T5-small` prompt-based correction | Post-processed transcription |
| Evaluation | Predictions + ground truth | `CER` and `WER` after conservative normalization | Comparable metrics |

## Data Used

The printed-source test set contains six source PDFs and six matching transcription files:

- `Buendia - Instruccion.pdf`
- `Covarrubias - Tesoro lengua.pdf`
- `Guardiola - Tratado nobleza.pdf`
- `PORCONES.228.38 1646.pdf`
- `PORCONES.23.5 - 1628.pdf`
- `PORCONES.748.6 1650.pdf`

The transcription files were parsed into page-level references using the markers already present in the dataset. The parsed result is stored in `artifacts/ground_truth_pages.json`.

## Evaluation Protocol

I used two metrics throughout the notebook:

| Metric | Why it matters here |
| --- | --- |
| `CER` | Best main metric for historical OCR because small glyph confusions matter |
| `WER` | Helps show when OCR errors break or hallucinate whole words |

To align the scoring with the transcription instructions, the evaluation:

- lowercases text
- ignores most accent variation
- preserves `ñ`
- applies conservative normalization for historical characters such as `ç`

This keeps the evaluation strict enough to be meaningful while still respecting the transcription notes supplied with the dataset.

## Baseline: Embedded PDF OCR Layer

Before running a learned OCR model, I evaluated the weak OCR layer already embedded in the editable PDFs. This is a useful baseline because it reflects the exact failure mode described in the project brief: standard OCR can partially read the page, but it struggles with historical typography, degraded scans, and inconsistent letterforms.

### Overall Baseline Results

| Stage | CER | WER | Reading |
| --- | ---: | ---: | --- |
| Raw PDF OCR layer | 0.549712 | 0.893475 | Practical baseline from the supplied files |
| Cleaned PDF OCR layer | 0.518879 | 0.891775 | Best numeric result in this submission |

### Baseline by Document

| Document | Baseline CER | Clean CER | Baseline WER | Clean WER | Reading |
| --- | ---: | ---: | ---: | ---: | --- |
| `Buendia - Instruccion.pdf` | 0.409409 | 0.356058 | 1.026636 | 0.951230 | Moderate difficulty |
| `Covarrubias - Tesoro lengua.pdf` | 0.196644 | 0.196644 | 0.589567 | 0.589153 | Easiest source in this sample |
| `Guardiola - Tratado nobleza.pdf` | 0.245838 | 0.235290 | 0.649865 | 0.661013 | Fairly manageable print |
| `PORCONES.228.38 1646.pdf` | 0.364733 | 0.341581 | 0.788000 | 0.828161 | Harder layout and print quality |
| `PORCONES.23.5 - 1628.pdf` | 0.928583 | 0.835862 | 1.229561 | 1.218518 | Very difficult historical print |
| `PORCONES.748.6 1650.pdf` | 1.000000 | 1.000000 | 1.000000 | 1.000000 | Essentially unreadable to the weak OCR layer |

The main lesson from the baseline is that source difficulty varies sharply across the corpus. `Covarrubias` and `Guardiola` are relatively readable, while the `PORCONES` sources are much more hostile to OCR.

## Main-Text Detection

To address the requirement that the model should focus on the main text and ignore embellishments, I added a lightweight layout step before OCR. The notebook detects the densest printed text block using thresholding and projection profiles, crops to that region, and then segments the cropped region into line images.

This is not yet a learned detector, but it is an appropriate lightweight choice for a screening submission because it clearly separates:

- page understanding
- line extraction
- recognition

That makes the OCR stage much easier to evaluate honestly.

The same segmentation pipeline is also used to create aligned `(line image, line transcription)` pairs for later fine-tuning experiments.

## Transformer OCR Experiment

For the learned OCR stage I used `microsoft/trocr-base-printed`. This is a sensible transformer baseline for printed text, but it is not adapted to early modern Spanish typography. That is important when reading the results: this experiment is as much about identifying the bottleneck as it is about maximizing the raw score.

To keep runtime manageable, I evaluated one transcribed page per source document. The page used for each source is the first page for which the provided transcription file contains ground truth.

### Page-Level TrOCR Results

| Document | Page | Lines | TrOCR CER | TrOCR WER | Reading |
| --- | ---: | ---: | ---: | ---: | --- |
| `Buendia - Instruccion.pdf` | 2 | 19 | 0.286179 | 0.646018 | Strongest transformer result |
| `Covarrubias - Tesoro lengua.pdf` | 7 | 16 | 0.424805 | 0.872340 | Reasonable, but weaker than baseline |
| `Guardiola - Tratado nobleza.pdf` | 12 | 1 | 0.992647 | 1.000000 | Poor fit on this page |
| `PORCONES.228.38 1646.pdf` | 1 | 28 | 0.916667 | 1.115044 | Significant historical-print difficulty |
| `PORCONES.23.5 - 1628.pdf` | 1 | 24 | 1.475207 | 1.086957 | Worst transformer page in the sample |
| `PORCONES.748.6 1650.pdf` | 1 | 24 | 0.808943 | 0.965116 | Better than some hard pages, still weak overall |

### Mean TrOCR Result

| Stage | CER | WER | Reading |
| --- | ---: | ---: | --- |
| `TrOCR` | 0.817408 | 0.947579 | Did not beat the embedded PDF OCR overall |

This result is important even though it is not the best score. It shows that a generic transformer OCR model is not enough by itself for this corpus. The experiment still supports the project direction, because it demonstrates why domain adaptation is necessary.

## Late-Stage LLM Cleanup

For the late correction stage I used `google/flan-t5-small`. The model receives the `TrOCR` output plus the transcription notes and is prompted to clean the OCR conservatively rather than modernize aggressively.

This design choice follows the prompt closely: the language model is not used as the recognizer itself, but as a correction module after OCR.

### TrOCR + LLM Page-Level Results

| Document | Page | TrOCR CER | LLM CER | Delta CER | Reading |
| --- | ---: | ---: | ---: | ---: | --- |
| `Buendia - Instruccion.pdf` | 2 | 0.286179 | 0.279675 | -0.006504 | Slight improvement |
| `Covarrubias - Tesoro lengua.pdf` | 7 | 0.424805 | 0.589844 | +0.165039 | Degraded |
| `Guardiola - Tratado nobleza.pdf` | 12 | 0.992647 | 0.992647 | +0.000000 | No change |
| `PORCONES.228.38 1646.pdf` | 1 | 0.916667 | 0.775298 | -0.141369 | Clear improvement |
| `PORCONES.23.5 - 1628.pdf` | 1 | 1.475207 | 0.882231 | -0.592976 | Strongest recovery |
| `PORCONES.748.6 1650.pdf` | 1 | 0.808943 | 0.947154 | +0.138211 | Degraded |

### Mean TrOCR + LLM Result

| Stage | CER | WER | Reading |
| --- | ---: | ---: | --- |
| `TrOCR + FLAN cleanup` | 0.744475 | 0.922096 | Better than raw TrOCR, still weaker than the PDF baseline |

The LLM stage therefore behaves the way a late-stage cleanup module often does on noisy OCR: it helps selectively, especially on harder pages, but it is not yet reliable enough to serve as a final correction system.

## Final Comparison

| System | CER | WER | Relative reading |
| --- | ---: | ---: | --- |
| Embedded PDF OCR | 0.549712 | 0.893475 | Strongest overall baseline |
| Embedded PDF OCR + cleaning | 0.518879 | 0.891775 | Best numerical result in this submission |
| Transformer OCR (`TrOCR`) | 0.817408 | 0.947579 | Clear need for domain adaptation |
| Transformer OCR + LLM cleanup | 0.744475 | 0.922096 | Partial recovery, but not enough to beat the baseline |

## What These Results Mean

The submission produced a useful and honest outcome:

- the baseline OCR layer is still stronger overall than the off-the-shelf transformer model
- the transformer model does help on specific pages, especially where line structure is recovered cleanly
- the language-model cleanup step can repair some hard cases, but only inconsistently
- the real bottleneck is not whether a transformer can be used at all, but whether it can be adapted to this historical domain

For a screening task, that is a meaningful result. It shows the problem was approached with the right architecture, the right evaluation, and the right late-stage LLM role, while also identifying the next technical step clearly.

## Fine-Tuning Path Included in the Repository

To address that bottleneck directly, the repository includes a minimal fine-tuning path for `TrOCR`:

- `pipeline_utils.py` exports aligned line-image/transcription pairs from the transcribed pages
- `finetune_trocr_lines.py` builds a train/validation split by page
- the line-level extraction path already produced `404` aligned line samples in a Colab run, split into `358` training lines and `46` validation lines

This is exactly the direction I would pursue next, because it turns the screening notebook into a real model-adaptation workflow rather than a pure pretrained-model demo.

## Qualitative Reading of the Errors

On `Buendia - Instruccion.pdf`, the embedded OCR recovered a surprising amount of text but introduced punctuation noise, spacing errors, and broken words. `TrOCR` produced visually cleaner line structure, but it also introduced lexical distortions such as `TESUS`, `DOSTORES`, and `CONIAGRA`. The FLAN cleanup stage made only modest improvements there.

More generally, the model outputs often looked cleaner at the surface level than the embedded OCR layer, but they were not yet more faithful to the supplied transcription. That mismatch is exactly why fine-tuning matters for this corpus.

## If This Were Extended into the Full Project

If selected for the full `175`-hour project, I would treat this screening submission as the foundation and then prioritize:

- stabilizing layout detection and line extraction across more pages per source
- fine-tuning the OCR backbone on the provided transcribed pages and additional compatible historical-print data
- comparing decoding strategies and lexicon-constrained post-processing
- replacing the lightweight cleanup model with a stronger historically constrained LLM or VLM stage
- packaging the workflow into a cleaner historian-facing validation or annotation pipeline

## Repository Layout

| Path | Purpose |
| --- | --- |
| `test1_ocr_pipeline.ipynb` | Main screening-task notebook |
| `pipeline_utils.py` | Shared helpers for parsing, OCR, cleanup, and evaluation |
| `finetune_trocr_lines.py` | Lightweight line-level fine-tuning entry point |
| `artifacts/ground_truth_pages.json` | Parsed page-level ground truth |
| `artifacts/baseline_metrics.csv` | Saved baseline metrics |

## Repository Note

The `data/` and `models/` directories are intentionally excluded from Git because they are large local runtime assets used for notebook and Colab execution. The repository is therefore designed to present the method, the notebook, and the lightweight reproducibility artifacts, rather than the full runtime payload.
