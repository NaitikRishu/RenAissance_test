# RenAIssance Test I

This folder contains my screening-task submission for the printed-text OCR track of the RenAIssance project.

The notebook is built around a simple end-to-end pipeline for seventeenth-century Spanish printed material:

1. parse the provided `.docx` transcriptions into page-level ground truth
2. render the scanned PDF pages as images
3. detect the main text region with a projection-based crop
4. segment the cropped page into text lines
5. run a transformer OCR model (`TrOCR`) on those lines
6. apply a late-stage language-model cleanup pass (`FLAN-T5-small`)
7. evaluate the outputs with `CER` and `WER`

The main notebook is `test1_ocr_pipeline.ipynb`. Supporting code lives in `pipeline_utils.py`.

In addition to the notebook workflow, the repository now includes `finetune_trocr_lines.py`, a small training script that turns the segmented page lines and transcribed text into a line-level dataset for domain adaptation experiments with `TrOCR`.

## Data used

The printed-source test set contains six source PDFs and matching transcription files:

- `Buendia - Instruccion.pdf`
- `Covarrubias - Tesoro lengua.pdf`
- `Guardiola - Tratado nobleza.pdf`
- `PORCONES.228.38 1646.pdf`
- `PORCONES.23.5 - 1628.pdf`
- `PORCONES.748.6 1650.pdf`

The `.docx` transcriptions were parsed into page-level references using the `PDF pN` markers included in the files. The parsed version is saved in `artifacts/ground_truth_pages.json`.

## Evaluation setup

I used two metrics throughout the notebook:

- `CER` (Character Error Rate)
- `WER` (Word Error Rate)

For normalization, the evaluation lowercases text, ignores most accent differences, preserves `ñ`, and applies a conservative historical-character normalization step so the scores match the instructions in the transcription notes more closely.

## Baseline

Before running a learned OCR model, I evaluated the weak text layer already embedded in the editable PDFs. This serves as a practical baseline because it reflects the kind of OCR failure the task is concerned with.

### Baseline mean scores across all transcribed pages

| Stage | CER | WER |
| --- | ---: | ---: |
| Raw PDF OCR layer | 0.549712 | 0.893475 |
| Cleaned PDF OCR layer | 0.518879 | 0.891775 |

### Baseline scores by document

| Document | Baseline CER | Baseline WER | Clean CER | Clean WER |
| --- | ---: | ---: | ---: | ---: |
| Buendia - Instruccion.pdf | 0.409409 | 1.026636 | 0.356058 | 0.951230 |
| Covarrubias - Tesoro lengua.pdf | 0.196644 | 0.589567 | 0.196644 | 0.589153 |
| Guardiola - Tratado nobleza.pdf | 0.245838 | 0.649865 | 0.235290 | 0.661013 |
| PORCONES.228.38 1646.pdf | 0.364733 | 0.788000 | 0.341581 | 0.828161 |
| PORCONES.23.5 - 1628.pdf | 0.928583 | 1.229561 | 0.835862 | 1.218518 |
| PORCONES.748.6 1650.pdf | 1.000000 | 1.000000 | 1.000000 | 1.000000 |

The baseline is uneven. `Covarrubias` and `Guardiola` are comparatively manageable, while the two `PORCONES` sources and `PORCONES.748.6 1650.pdf` are much harder.

## Main-text detection

The notebook uses a lightweight projection-based crop to isolate the densest printed text block on the page before OCR. This is not a learned detector, but it does help the model ignore some surrounding material and ornaments in the supplied scans.

After cropping, the page is split into individual line images using horizontal projection thresholds and simple segment merging.

Those segmented lines are also used to build `(line image, line transcription)` pairs for fine-tuning experiments. On a quick validation slice, the current extraction produces usable supervision, for example:

- `Buendia - Instruccion.pdf`, page 2: 19 segmented image lines, 22 reference lines, 19 aligned training pairs
- `Covarrubias - Tesoro lengua.pdf`, page 7: 16 segmented image lines, 16 aligned training pairs

## Transformer OCR experiment

For the learned OCR stage I used `microsoft/trocr-base-printed`.

To keep runtime manageable in Colab, I evaluated one transcribed page per source document. The page used for each source is the first page in that source for which ground truth was available in the provided transcription file.

### Transformer OCR page-level results

| Document | Page | Lines | TrOCR CER | TrOCR WER |
| --- | ---: | ---: | ---: | ---: |
| Buendia - Instruccion.pdf | 2 | 19 | 0.286179 | 0.646018 |
| Covarrubias - Tesoro lengua.pdf | 7 | 16 | 0.424805 | 0.872340 |
| Guardiola - Tratado nobleza.pdf | 12 | 1 | 0.992647 | 1.000000 |
| PORCONES.228.38 1646.pdf | 1 | 28 | 0.916667 | 1.115044 |
| PORCONES.23.5 - 1628.pdf | 1 | 24 | 1.475207 | 1.086957 |
| PORCONES.748.6 1650.pdf | 1 | 24 | 0.808943 | 0.965116 |

### Transformer OCR mean scores

| Stage | CER | WER |
| --- | ---: | ---: |
| TrOCR | 0.817408 | 0.947579 |

The transformer OCR pass did not outperform the embedded PDF text layer overall. On `Buendia`, it did noticeably better than the baseline, but performance dropped sharply on several harder pages. That is consistent with using a general printed-text model without any fine-tuning on this historical material.

## Late-stage LLM cleanup

For the late-stage correction step I used `google/flan-t5-small`. The model takes the `TrOCR` output together with the transcription notes and attempts a conservative cleanup pass.

### Transformer + LLM page-level results

| Document | Page | TrOCR CER | LLM CER | TrOCR WER | LLM WER |
| --- | ---: | ---: | ---: | ---: | ---: |
| Buendia - Instruccion.pdf | 2 | 0.286179 | 0.279675 | 0.646018 | 0.628319 |
| Covarrubias - Tesoro lengua.pdf | 7 | 0.424805 | 0.589844 | 0.872340 | 0.904255 |
| Guardiola - Tratado nobleza.pdf | 12 | 0.992647 | 0.992647 | 1.000000 | 1.000000 |
| PORCONES.228.38 1646.pdf | 1 | 0.916667 | 0.775298 | 1.115044 | 1.000000 |
| PORCONES.23.5 - 1628.pdf | 1 | 1.475207 | 0.882231 | 1.086957 | 1.000000 |
| PORCONES.748.6 1650.pdf | 1 | 0.808943 | 0.947154 | 0.965116 | 1.000000 |

### Transformer + LLM mean scores

| Stage | CER | WER |
| --- | ---: | ---: |
| TrOCR + FLAN cleanup | 0.744475 | 0.922096 |

The LLM cleanup stage helped on some harder pages, especially `PORCONES.228.38 1646.pdf` and `PORCONES.23.5 - 1628.pdf`, but the improvement was inconsistent. In its current form, the cleanup model is best understood as a post-processing experiment rather than a final correction system.

## Final comparison

| Stage | CER | WER |
| --- | ---: | ---: |
| Baseline PDF OCR | 0.549712 | 0.893475 |
| Transformer OCR (TrOCR) | 0.817408 | 0.947579 |
| Transformer OCR + LLM cleanup | 0.744475 | 0.922096 |

The main takeaway is straightforward:

- the embedded PDF OCR layer is still the strongest result in this initial pass
- the off-the-shelf transformer model is not enough by itself for these sources
- the late-stage language-model step recovers some errors, but not enough to beat the baseline overall

That is still a useful result for the screening task because it shows where the bottleneck is: the OCR model needs domain adaptation or fine-tuning on early modern print before the language-model stage can consistently help.

## Fine-tuning path included in the repository

To address that bottleneck more directly, the repository includes a minimal fine-tuning path for `TrOCR`:

- `pipeline_utils.py` can export aligned line-image/transcription pairs from the transcribed pages
- `finetune_trocr_lines.py` builds a train/validation split by page
- the script evaluates the base checkpoint on the validation lines, fine-tunes for a small number of steps, and then reports before/after `CER` and `WER`

Example command:

```bash
python finetune_trocr_lines.py --steps 150 --batch-size 4 --lr 5e-5
```

The intention here is to keep the training experiment lightweight enough to run in Colab while still showing the model-adaptation path that the screening task is really asking for.

## Qualitative note

On `Buendia - Instruccion.pdf`, the baseline OCR recovered large parts of the opening page but still produced heavy punctuation noise and broken words. `TrOCR` produced cleaner uppercase line structure, but it introduced strong lexical distortions such as `TESUS`, `DOSTORES`, and `CONIAGRA`. The FLAN cleanup stage made only minor improvements on that page.

This pattern repeated elsewhere: the transformer output was often visually more regular than the embedded OCR, but not yet more faithful to the ground truth.

## What I would do next

If I were continuing this as a project rather than a screening task, the next steps would be:

- fine-tune `TrOCR` on the provided page-level ground truth instead of using the base checkpoint directly
- improve the page-layout step with a learned text-region detector
- normalize and batch line crops more carefully before recognition
- replace the small cleanup model with a stronger late-stage LLM and constrain it more tightly to historical spelling rules

## What I would do with the full 175 hours

If selected for the full project, I would break the work down roughly like this:

- `Weeks 1-2`: stabilize preprocessing, line extraction, and evaluation on a broader set of pages
- `Weeks 3-5`: fine-tune the OCR model on historical Spanish print and compare several decoding / cleanup strategies
- `Weeks 6-7`: strengthen language-model post-processing with better prompts, lexicon constraints, and historical spelling handling
- `Weeks 8-9`: expand evaluation across more documents and typographic styles, then carry out error analysis
- `Weeks 10+`: package the pipeline for annotation or validation workflows and document the results cleanly for researchers

## File layout

- `test1_ocr_pipeline.ipynb`: main notebook
- `pipeline_utils.py`: helper functions used by the notebook
- `finetune_trocr_lines.py`: minimal fine-tuning script for line-level `TrOCR` adaptation
- `artifacts/ground_truth_pages.json`: parsed ground truth
- `artifacts/baseline_metrics.csv`: baseline page-level metrics

The notebook outputs also contain the page-level transformer and transformer+LLM tables reproduced in this README.

## Repository note

The `data/` and `models/` directories are intentionally not tracked in Git because they are large local runtime assets used for Colab and notebook execution. The repository is meant to contain the code, notebook, and lightweight result artifacts needed to reproduce the workflow structure.
