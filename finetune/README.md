# Fine-tuning (Optional)

This folder is a starter for fine-tuning (separate from the RAG app).

## RAG vs Fine-tuning
- **RAG** (what this project does): retrieves your documents at query time. Best for changing/up-to-date knowledge.
- **Fine-tuning**: trains model weights on examples. Best for style/behavior/task format.

You can combine both: fine-tune for behavior, use RAG for knowledge.

## Starter dataset
- `sample_finetune_data.jsonl` (tiny example; replace with your real data)

## Recommended (easy path)
Use Unsloth QLoRA on a CUDA GPU (Colab/Linux/WSL) with a small Qwen model.

Example (concept):
```python
from unsloth import FastLanguageModel
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen3-4B-unsloth-bnb-4bit",
    max_seq_length=2048,
    load_in_4bit=True,
)
```

Then train with TRL `SFTTrainer` on your JSONL dataset.

## Notes
- On Windows without NVIDIA CUDA, local fine-tuning is limited.
- For your current local setup, RAG + local Ollama Qwen is the practical path.
