# Text-to-SQL with QLoRA

Fine-tuned **Qwen2.5-1.5B-Instruct** to turn a table schema and an English question into a single SQL query, using 4-bit QLoRA on a free Colab T4 GPU.

## Problem
Small general-purpose LLMs ramble, add explanations, and ignore the required output format, so their SQL is unusable as-is. I fine-tuned one to output only the SQL query.

## Approach
- **Model:** Qwen2.5-1.5B-Instruct, loaded in 4-bit (NF4)
- **Method:** QLoRA (LoRA r=16, alpha=32, dropout 0.05, on all attention and MLP projections), about 1% of parameters trained
- **Data:** 2,000 examples from `b-mc2/sql-create-context` (1,950 train / 50 held-out test)
- **Prompt format:** `### Schema` / `### Question` / `### SQL`, followed by the answer and an end-of-text token so the model learns to stop
- **Training:** 1 epoch, effective batch size 16 (4 x 4 gradient accumulation), learning rate 2e-4, cosine schedule, 10 warmup steps, fp16
- **Hardware:** free Google Colab T4 GPU

## Results
Evaluated on 50 held-out examples with greedy decoding, using the same test set and settings before and after fine-tuning.

| Metric | Base model | Fine-tuned |
|---|---|---|
| Normalized exact match | 0% | **78%** |
| Execution accuracy* | 2% | **92%** |

![results](results.png)

- **Normalized exact match** ignores case and whitespace, so it is not fully strict.
- ***Execution accuracy** runs both queries on empty SQLite tables, so it is an upper bound and can count two different queries as equal.
- True accuracy lies somewhere between the two numbers.
- The base model scores near zero mainly because it does not follow the required output format, so most of the gain comes from learning the format and the schema-to-SQL pattern, not new SQL knowledge.

## Example outputs
![examples](examples.png)

4 of the 5 examples shown are correct. In the 4th, the model wrote `COUNT(attendance)` where the question only asked for `attendance`, so it added an aggregation that wasn't requested.

## Demo
A Gradio app (in the notebook) takes a table schema and a question and returns SQL.

![demo](demo1.png)

## Limitations
- Small training set (1,950 examples) and only one epoch
- Occasional wrong aggregation (see the example above)
- The metric ignores case differences inside string values
- Small test set (50), so the percentages are noisy
- Execution accuracy uses empty tables
- Mostly simple single-table queries

## Next steps
- Insert sample rows into the tables so execution accuracy is reliable
- Train on more data and test on a harder dataset such as Spider
- Compare LoRA ranks (8, 16, 32)
- Use an LLM judge as a third evaluation signal

## Model
Adapter on Hugging Face: https://huggingface.co/YOUR_HF_USERNAME/qwen2.5-text-to-sql-lora

## How to run
1. Open `sql_qlora_finetune.ipynb` in Google Colab and set Runtime to **T4 GPU**.
2. Run the cells in order (install, data and model, baseline, training, evaluation, demo).
3. Install dependencies locally with `pip install -r requirements.txt` if you are not using Colab.

## Files
- `sql_qlora_finetune.ipynb`: full notebook (training, evaluation, demo)
- `requirements.txt`: dependencies
- `results.png`, `examples.png`, `demo1.png`: screenshots

## Tech stack
Python, Hugging Face Transformers, PEFT, TRL, bitsandbytes, Gradio
