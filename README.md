# RenAIssance Test I

This repository contains my screening task submission for the printed-text OCR track of the RenAIssance project.

I focused on the printed-source task. The main idea was to build a small end-to-end pipeline instead of treating this as only an OCR benchmark. So the workflow in the notebook does four things:

1. parses the provided transcription files into page-level ground truth
2. finds the main printed text on the page and ignores some surrounding decoration/noise
3. runs a transformer OCR model on the segmented text lines
4. applies an LLM only as a late cleanup step, which is how the task describes it

The main notebook is `test1_ocr_pipeline.ipynb`. Helper code is in `pipeline_utils.py`.

## Files in this repository

| File | Purpose |
| --- | --- |
| `test1_ocr_pipeline.ipynb` | Main submission notebook |
| `pipeline_utils.py` | OCR, parsing, evaluation, and cleanup helpers |
| `finetune_trocr_lines.py` | Extra script for line-level TrOCR fine-tuning experiments |
| `artifacts/ground_truth_pages.json` | Parsed page-level references from the transcription files |
| `artifacts/baseline_metrics.csv` | Saved baseline metrics |

## Data used

The printed dataset contains these six source PDFs:

- `Buendia - Instruccion.pdf`
- `Covarrubias - Tesoro lengua.pdf`
- `Guardiola - Tratado nobleza.pdf`
- `PORCONES.228.38 1646.pdf`
- `PORCONES.23.5 - 1628.pdf`
- `PORCONES.748.6 1650.pdf`

Each source has a matching `.docx` transcription file. I parsed the `PDF pN` markers from those files to create page-level supervision.

## What I tried

### 1. Baseline from the OCR text already embedded in the PDFs

The editable PDFs already contain a weak OCR text layer. I used that first because it is a realistic baseline for the problem described in the project: standard OCR gets some text, but often fails badly on early modern print.

### 2. Main-text detection

Before OCR, I crop the page to the densest printed text region using a simple projection-based method. This is not a learned detector, but it helps keep the model focused on the main text instead of page ornaments and margins.

### 3. Transformer OCR

For the OCR model, I used `microsoft/trocr-base-printed`. The pages are segmented into lines, OCR is run line by line, and then the page is reconstructed from the line outputs.

### 4. Late-stage language-model cleanup

For the final cleanup step, I used `FLAN-T5-small`. I used it only after OCR, not as the main recognizer. The prompt asks it to make conservative corrections and avoid aggressive modernization.

## Evaluation

I used:

- `CER` for character-level OCR quality
- `WER` for word-level OCR quality

The scoring also applies light normalization based on the dataset notes:

- lowercase text
- ignore most accent differences
- preserve `ñ`
- handle a few historical characters conservatively

## Main results

### Overall comparison

| System | CER | WER |
| --- | ---: | ---: |
| Embedded PDF OCR | 0.549712 | 0.893475 |
| Embedded PDF OCR + cleaning | 0.518879 | 0.891775 |
| TrOCR | 0.817408 | 0.947579 |
| TrOCR + FLAN cleanup | 0.744475 | 0.922096 |

### TrOCR results by evaluated page

| Document | Page | Lines | CER | WER |
| --- | ---: | ---: | ---: | ---: |
| `Buendia - Instruccion.pdf` | 2 | 19 | 0.286179 | 0.646018 |
| `Covarrubias - Tesoro lengua.pdf` | 7 | 16 | 0.424805 | 0.872340 |
| `Guardiola - Tratado nobleza.pdf` | 12 | 1 | 0.992647 | 1.000000 |
| `PORCONES.228.38 1646.pdf` | 1 | 28 | 0.916667 | 1.115044 |
| `PORCONES.23.5 - 1628.pdf` | 1 | 24 | 1.475207 | 1.086957 |
| `PORCONES.748.6 1650.pdf` | 1 | 24 | 0.808943 | 0.965116 |

### TrOCR + LLM cleanup by evaluated page

| Document | Page | TrOCR CER | LLM CER | TrOCR WER | LLM WER |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Buendia - Instruccion.pdf` | 2 | 0.286179 | 0.279675 | 0.646018 | 0.628319 |
| `Covarrubias - Tesoro lengua.pdf` | 7 | 0.424805 | 0.589844 | 0.872340 | 0.904255 |
| `Guardiola - Tratado nobleza.pdf` | 12 | 0.992647 | 0.992647 | 1.000000 | 1.000000 |
| `PORCONES.228.38 1646.pdf` | 1 | 0.916667 | 0.775298 | 1.115044 | 1.000000 |
| `PORCONES.23.5 - 1628.pdf` | 1 | 1.475207 | 0.882231 | 1.086957 | 1.000000 |
| `PORCONES.748.6 1650.pdf` | 1 | 0.808943 | 0.947154 | 0.965116 | 1.000000 |

## What I think these results show

The strongest overall result in this submission is still the cleaned OCR layer already embedded in the PDFs. The off-the-shelf `TrOCR` model did not beat that baseline overall, although it did perform well on some pages such as `Buendia`.

I do not think that makes the transformer experiment a failure. To me, it shows something useful:

- an off-the-shelf printed-text transformer is not enough for this material
- layout handling matters
- late-stage cleanup can recover some bad OCR pages, but not consistently
- the real next step is model adaptation or fine-tuning on this historical domain

That is also why I included the fine-tuning path in the repository.

## Fine-tuning extension

I also added `finetune_trocr_lines.py`, which takes the segmented page lines and builds a line-level dataset for domain adaptation experiments.

In one Colab run, the line extraction stage produced:

- `404` aligned line pairs in total
- `358` training lines
- `46` validation lines

I did not make the notebook depend on fine-tuning because I wanted the main submission to stay focused on the screening-task pipeline itself. But I included the script because fine-tuning is the most natural next step if this work continues.

## Qualitative note

A pattern I saw several times was that `TrOCR` often produced text that looked cleaner on the surface than the embedded PDF OCR, but was not actually closer to the ground truth. On `Buendia`, for example, the transformer output had cleaner-looking line structure but still introduced wrong words. The FLAN cleanup step helped a little there, but not enough to change the overall conclusion.

## If I continued this project

If this were extended into the full project, the first things I would do are:

- evaluate more than one page per source
- fine-tune the OCR model on the provided ground-truth pages
- improve region detection for more complex layouts
- strengthen the cleanup stage with a better constrained language model

## Note on repository contents

The `data/` and `models/` folders are not tracked in Git because they are large local runtime assets used during notebook and Colab execution. The repository is meant to show the code, notebook, and lightweight artifacts needed to understand the workflow.
