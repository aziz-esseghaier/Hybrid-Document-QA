# Document Q&A

Ask a question about English or French PDFs and get an answer that cites the pages it comes from. It handles charts, tables and scanned pages.

Try the live demo at https://huggingface.co/spaces/vziz/doc-qa-demo.

1. Upload one or more PDFs. The app reads the first 50 pages of each.
2. Wait until the document list shows the page count.
3. Type a question in English or French and press Ask.
4. Read the answer and its sources. Below the answer, the app shows the pages the model read, cited pages first.

Hugging Face gives each visitor 2 minutes of GPU time a day, or 5 minutes when logged in.

A visual retriever, tomoro-colqwen3-embed-4b, ranks the pages by their images. A text reranker, Qwen3-Reranker-4B, rereads the text of the best 20. Qwen3-VL-8B then answers from the top 5 pages, image and text. All the models are open source under Apache 2.0. Development uses ViDoRe V2 and the French ViDoRe V1 datasets, and the final test uses ViDoRe V3.

## Project layout

```
configs/             YAML settings: datasets at pinned revisions, models, experiments
src/doc_qa/          the Python package
  core/              settings, shared types, run records, attention for T4 GPUs
  ingest/            PDF text, OCR text cleaning, chunking
  retrieval/         visual search, reranking, text search baseline, Qdrant, fusion
  answer/            answer prompt, output checks, answer model
  evaluation/        dataset loaders, metrics, LLM judge
  pipeline.py        the full pipeline that the demo runs
scripts/             one script per step: download, OCR, embed, index, evaluate, answer, judge
demo/space/          the Hugging Face Space app
demo/modal_app.py    the same app for Modal, which needs a payment method
tests/               unit tests
results/             one folder per experiment: config, run record and scores, never document text
docker-compose.yml   Qdrant for local use
environment.yml      local conda environment
requirements-kaggle.txt  exact package versions of the Kaggle runs
```

## How to run it

### Local setup

The local machine runs the tests and the analyses that only read saved results.

```
conda env create -f environment.yml
conda activate doc-qa
copy .env.example .env        # on Linux: cp
pytest
docker compose up -d          # Qdrant on http://localhost:6333
```

### Kaggle setup

Every step that runs a model runs on Kaggle, with two T4 GPUs. In the notebook settings, turn Internet on, set the environment to "Pin to original environment" and add the secrets `HF_TOKEN`, `KAGGLE_USERNAME` and `KAGGLE_API_TOKEN`. The Kaggle secrets let the scripts save their outputs to private Kaggle Datasets. Start every session with this cell:

```python
!git clone https://github.com/<user>/Hybrid-Document-QA.git /kaggle/temp/Hybrid-Document-QA
%cd /kaggle/temp/Hybrid-Document-QA
!pip install -q -r requirements-kaggle.txt -e .
%run scripts/kaggle_setup.py          # add --qdrant to start Qdrant
```

`requirements-kaggle.txt` pins the package versions of every run so far. Kaggle's image already has them, except bitsandbytes. Run `kaggle_setup.py` with `%run` so that later cells see its settings. Data goes to `/kaggle/temp`, which Kaggle wipes when the session ends. Results go to `/kaggle/working/results`.

The commands below use the ESG reports. Any dataset key from `configs/datasets.yaml` works in place of `v2_esg_reports`.

### Data

```python
!python scripts/download_data.py --only v2_esg_reports   # without --only: every dev and test dataset
!python scripts/export_qrels.py                          # relevance judgments for the local analyses
!python scripts/check_overlap.py                         # needs every dataset; checks that no dev page is in the test set
!python scripts/check_training_overlap.py                # needs every dataset; looks for dev and test pages in the training pages
```

`check_training_overlap.py` compares the pixels of every French and English page of the VDR training set with every dev and test page. It downloads about 40 GB, one file at a time, and needs no GPU. `results/training_overlap/excluded_documents.csv` lists the VDR documents to leave out of training. `--max-files 1` tries one file per language.

### Page text

The dev datasets ship page images only, so PaddleOCR-VL reads every page. It gets its own environment because Paddle's CUDA libraries clash with PyTorch's.

```python
!pip install -q virtualenv
!python -m virtualenv -q /kaggle/temp/ocr-env
!/kaggle/temp/ocr-env/bin/pip install -q paddlepaddle-gpu==3.2.1 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
!/kaggle/temp/ocr-env/bin/pip install -q "paddleocr[doc-parser]==3.7.0" "paddlex==3.7.2" "sentencepiece==0.2.1" -e .
!/kaggle/temp/ocr-env/bin/python scripts/ocr_pages.py --dataset v2_esg_reports
!python scripts/ocr_store.py push --dataset v2_esg_reports    # saves the text to a private Kaggle Dataset
```

A worker that writes nothing for 15 minutes is restarted, and a page that hangs or fails on its own is saved with empty text, so one bad page can't stall the session.

Later sessions restore the text instead of running OCR again, then split it into pages and chunks. The reranking and answering steps need this.

```python
!python scripts/ocr_store.py pull --dataset v2_esg_reports
!python scripts/build_chunks.py --dataset v2_esg_reports
```

### Visual search

```python
%run scripts/kaggle_setup.py --qdrant
!python scripts/embed_visual.py --config configs/visual_tomoro.yaml --dataset v2_esg_reports
!python scripts/index_visual.py --config configs/visual_tomoro.yaml --dataset v2_esg_reports
!python scripts/eval_visual.py --config configs/visual_tomoro.yaml --dataset v2_esg_reports
!python scripts/qdrant_store.py push --branch visual --config configs/visual_tomoro.yaml --dataset v2_esg_reports --clean
```

`eval_visual.py` reports NDCG@10 and Recall@100 per query language. `qdrant_store.py push` saves the Qdrant collection to a private Kaggle Dataset, and `pull` restores it in a later session.

### Reranking

The reranker runs on Kaggle and reorders the top visual pages by reading their text:

```python
!python scripts/rerank_pages.py --config configs/rerank_tomoro.yaml --dataset v2_esg_reports
```

`eval_fusion.py` then scores the final ranking locally, from the saved rankings:

```
python scripts/eval_fusion.py --config configs/fusion_rerank_tomoro_top20.yaml
```

### Answering

The answer model reads the top 5 pages, image and text, and replies with an answer and the pages it cites.

```python
!python scripts/check_answer_model.py      # memory and speed on a few questions
!python scripts/answer_questions.py --dataset v2_esg_reports --out /kaggle/working/answers
```

The answers contain document text, so they go to `--out` and stay out of the repo. `results/` gets only ids, cited pages and timings.

### Grading answers

Gemma 4 31B grades each answer against the reference answers as correct, partially correct or incorrect. Accuracy is the share it grades correct.

```python
!python scripts/judge_answers.py --judge gemma4_31b --dataset v2_esg_reports --answers ANSWERS_DIR --out /kaggle/working/judgments
```

Then, locally, compare the answer settings on one dataset, or compute the dev accuracy of the chosen setting over every judged dataset. Both report 95% intervals.

```
python scripts/compare_settings.py --dataset v2_esg_reports
python scripts/answer_accuracy.py
```

We chose this judge with `label_sheet.py` and `compare_judges.py`, by its agreement with reference grades on 50 answers.

### Prompt comparison

`configs/answer_prompts.yaml` answers every dev question again with a second system prompt, "complete", which asks for every part of the question instead of a short answer. The run starts from the repo's results, so it only answers and grades the new prompt (about 7 GPU hours). After the setup cell, run this cell with Save & Run All, again until the log ends with "Every step is done":

```python
%env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
!python scripts/run_eval.py --config configs/eval_dev_prompts.yaml --text-dir /kaggle/working/text
```

It writes the paired difference from the "short" prompt to `results/answer_accuracy_5x1280-complete/`, with a 95% interval.

Longer answers can reach the 512-token reply limit, so both prompts run again with a 1,024-token limit, in the same way: first `configs/eval_dev_short_max1024.yaml`, then, once its results are committed, `configs/eval_dev_complete_max1024.yaml`, which is compared with it in `results/answer_accuracy_5x1280-complete-max1024/`. The answers files keep the raw text of rejected replies. From these runs, `configs/answer.yaml` and `configs/demo.yaml` use "complete" with a 1,024-token limit.

### Test set

`run_eval.py` runs the whole evaluation on the ViDoRe V3 test set, with every setting chosen on dev. It scores retrieval on every English and French question, and answers and grades a fixed random sample of about 100 questions per dataset, each in both languages. Questions that share the same relevant pages are drawn together. The page text is the text V3 ships with each page. The run needs about 27 GPU hours, so it spans several Kaggle sessions. After each step it saves its results to a private Kaggle Dataset, and the next session starts from there.

After the setup cell, run this cell with Save & Run All. Run the notebook again until the log ends with "Every step is done."

```python
%env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
%run scripts/kaggle_setup.py --qdrant
!python scripts/run_eval.py --text-dir /kaggle/working/text      # --dry-run lists the steps left
```

The answers and the judge's explanations quote the documents, so they go to `--text-dir` and stay out of `results/`. A session starts no new step after 11 hours, which `--hours` changes. Then, locally, compute the answer accuracy on the test set and write the final report:

```
python scripts/answer_accuracy.py --role test
python scripts/final_report.py
```

`final_report.py` writes `results/final_report/report.md`. It puts the test scores next to dev and the ViDoRe V3 paper, and compares our visual retrieval with the retriever's model card.

### Fine-tuning the reranker

The training data comes from VDR, in French and English. Per language, 750 training and 100 validation questions are drawn, one per document, from the documents `check_training_overlap.py` didn't exclude. Validation and training share no document. Each question keeps its right page and the first wrong pages VDR lists for it: 3 for training, 7 for validation. The reranker reads text, so these pages (about 7,600) go through OCR first, in the environment from "Page text". `prepare_reranker_data.py` runs before and after the OCR. The first time, it saves the images of the pages to OCR. The second time, it writes the training files.

```python
!python scripts/prepare_reranker_data.py
!/kaggle/temp/ocr-env/bin/python scripts/ocr_pages.py --dataset vdr_reranker --images /kaggle/temp/data/derived/training/reranker/images --hours 10
!python scripts/ocr_store.py push --dataset vdr_reranker --allow-partial
!python scripts/prepare_reranker_data.py
```

The OCR takes more than one session. `--hours` stops it in time to save the text. The next session runs `ocr_store.py pull --dataset vdr_reranker`, then the same cells, and the OCR skips the pages already done. Each run of `prepare_reranker_data.py` reads the questions from every VDR file (about 40 GB, one file at a time). `/kaggle/temp` is wiped between sessions, so a training session also pulls the text and runs `prepare_reranker_data.py` first.

`train_reranker.py` trains LoRA layers on Qwen3-Reranker-4B with both GPUs. For each question, the loss pushes the score of the right page above the scores of 3 wrong ones. It reads `pages.jsonl`, `train.jsonl` and `validation.jsonl` from `derived/training/reranker/` in the data folder; the top of the script lists their fields.

```python
!pip uninstall -y -q torchao   # Kaggle's version is too old for peft, which then won't add LoRA layers; unused here
%env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
!torchrun --nproc_per_node 2 scripts/train_reranker.py --trial   # 10 steps on the longest pages: memory and speed
!torchrun --nproc_per_node 2 scripts/train_reranker.py
```

Checkpoints go to a private Hugging Face repo, so `HF_TOKEN` needs write access. If a session ends early, run the same command again and it continues from the last checkpoint. `results/reranker_lora/summary.json` has the validation scores before and after training.

To test the adapter on dev, put its Hub repo and commit in `configs/rerank_tomoro_lora.yaml`. Rerank every dev dataset on Kaggle, after restoring its page text:

```python
!pip uninstall -y -q torchao
!python scripts/rerank_pages.py --config configs/rerank_tomoro_lora.yaml --dataset v2_esg_reports
```

Then compare it with the original reranker, locally:

```
python scripts/eval_fusion.py --config configs/fusion_rerank_tomoro_lora.yaml
```

To follow the training on Weights & Biases, set `WANDB_API_KEY`. Locally it goes in `.env`. On Kaggle, add it as a secret and run this cell before the training:

```python
import os
from kaggle_secrets import UserSecretsClient
os.environ["WANDB_API_KEY"] = UserSecretsClient().get_secret("WANDB_API_KEY")
```

Without a key, the training runs without W&B.

### Demo

```
hf auth login                                                # needs a token with write access
python scripts/push_space.py --space <user>/doc-qa-demo --public
```

Select ZeroGPU in the Space settings once. The Space then installs its packages, downloads the models and starts.

### Baselines and checks

These scripts build the baselines that the results report next to the final pipeline, and check the data.

- `embed_text.py`, `index_text.py` and `eval_text.py` build the text search baseline, with dense and BM25 search. `eval_fusion.py --config configs/fusion_tomoro.yaml` tests merging it with visual search.
- The visual scripts with `configs/visual.yaml` run nemotron-colembed-vl-4b-v2, the earlier visual retriever. Its license forbids commercial use, so it is only a reference.
- `build_bridge.py`, `analyze_bridge.py` and `check_garbled.py` compare text from the PDF layer with OCR text.
