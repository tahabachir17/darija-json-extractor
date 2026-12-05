# Darija/French customer message extraction

<!-- RESULTS START -->
| Metric (n=200) | Fine-tuned Qwen2.5-1.5B | Qwen2.5-7B (3-shot) |
|---|---:|---:|
| Intent accuracy | Pending | Pending |
| Urgency accuracy | Pending | Pending |
| Entity micro F1 | Pending | Pending |
| Exact record accuracy | Pending | Pending |
| Valid JSON/schema rate | Pending | Pending |
| Median latency | Pending | Pending |
| P95 latency | Pending | Pending |
| API spend / 1,000 | $0 | $0 |
<!-- RESULTS END -->

**Status:** The free pipeline and demo are implemented. The accuracy and latency rows remain pending until 200 examples have been reviewed, the adapter has been trained, and both benchmarks have run. Zero API spend reflects self-run public models on free Colab; it does not imply unlimited compute or zero electricity cost. No measured number is estimated here.

The extractor turns a short Darija, French, or mixed ecommerce message into a JSON object with one intent, four explicit entities, and urgency. For example:

```text
salam, commande dyali ma wslatch mn 3 jours
```

```json
{"intent":"delivery_issue","entities":{"order_id":null,"product":null,"location":null,"time_reference":"3 jours"},"urgency":"medium"}
```

See [SPEC.md](SPEC.md) for the full label policy and scoring contract. Synthetic labels are drafts; the test set requires human correction.

## 1. Create candidates for free

On your computer, use Python 3.10+ and package the source files for Colab:

```bash
python scripts/make_colab_bundle.py
```

Open [notebooks/generate_colab.ipynb](notebooks/generate_colab.ipynb) in **free Google Colab**, select a GPU runtime, and upload `colab_bundle.zip`. It runs the public [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) in 4-bit and writes 1,008 draft examples to your Google Drive so a disconnected session can resume. Download `candidates.jsonl` to `data/`. No OpenAI key or GPU in your computer is needed. [Colab's free GPU access varies with availability and usage](https://research.google.com/colaboratory/faq.html).

## 2. Review and split data

```bash
python -m darija_extract.prepare review --candidates data/candidates.jsonl --output data/review.csv
```

Open `data/review.csv` and manually inspect each of its 200 rows. Correct the message and labels as needed, keep entity values as exact substrings, and set `approved` to `yes` for every reviewed row. Have a Darija/French speaker check naturalness and ambiguous intent/urgency cases. The split command refuses incomplete review, duplicate IDs, or normalized duplicate messages:

```bash
python -m darija_extract.prepare split --candidates data/candidates.jsonl --review data/review.csv --out-dir data
```

This produces `train.jsonl`, `val.jsonl`, and a frozen `test.jsonl`. Keep the test set out of training and prompt selection. The review CSV and JSONL files are ignored by Git by default because they may contain customer-like text; synthetic generation still requires privacy inspection before sharing.

## 3. Train QLoRA in Colab

Open [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb) in free Colab with a GPU runtime. Upload `train.jsonl`, `val.jsonl`, and `darija_extract/prompts.py` when prompted. The notebook fine-tunes [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) in 4-bit with an Unsloth LoRA adapter, evaluates validation loss, and downloads `adapter.zip`. Keep `test.jsonl` out of this notebook.

## 4. Benchmark

Open [notebooks/benchmark_colab.ipynb](notebooks/benchmark_colab.ipynb) in free Colab. Upload the source bundle, reviewed `test.jsonl`, `train.jsonl`, and `adapter.zip`. It benchmarks the fine-tuned 1.5B model and an unfine-tuned 7B three-shot baseline on the same 200 messages, prints a comparison table, and downloads reports plus the updated README. Run `python scripts/make_colab_bundle.py` again before uploading if the source changed.

The equivalent command-line comparison, if you already have suitable compute, is:

```bash
python -m darija_extract.benchmark --backend local --adapter adapter --test data/test.jsonl --train data/train.jsonl --output results/local.json
python -m darija_extract.benchmark --backend local_fewshot --base Qwen/Qwen2.5-7B-Instruct --test data/test.jsonl --train data/train.jsonl --output results/baseline.json
python -m darija_extract.compare --local results/local.json --baseline results/baseline.json --write-readme
```

`--limit 5` is available for a smoke run, but the comparison command rejects it. Raw outputs, usage, SHA-256 data hashes, prompt version, shot IDs, and runtime are retained in the result JSON. The baseline uses three fixed training examples, one per language style. Both models are warmed once before timing. Free Colab compute is quota-limited; record the GPU type alongside any published latency. API spend for both public models is $0, while compute cost is outside that metric.

The scorer treats a response as valid only if it is a bare JSON object matching the full schema. Invalid outputs count as wrong on all accuracy metrics. Entity F1 uses exact spans after case and whitespace normalization; exact record accuracy requires all fields to match. See [Hugging Face PEFT guidance](https://huggingface.co/docs/transformers/peft) for adapter loading and [Unsloth's fine-tuning guide](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide) for QLoRA details.

## 5. Demo

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

After downloading `adapter.zip`, unzip it into `adapter/` and install `requirements.txt` in a local Python environment. Set `DARIJA_ADAPTER` to another adapter path if necessary. The app can run on CPU, though it will be slower than Colab. A GPU in your computer is not required.

## Optional GPT-4o-mini comparison

Your original comparison target was GPT-4o-mini. Its API requires a separate credential and may incur charges, so it is **optional** and not part of the free path. If you later want that exact comparison, install `requirements-openai.txt`, set `OPENAI_API_KEY`, and run the OpenAI backend with current input/output prices from the [pricing page](https://platform.openai.com/pricing/). The same scorer and reviewed test set work for either baseline.

## Verify code

```bash
python -m unittest discover -s tests
```
