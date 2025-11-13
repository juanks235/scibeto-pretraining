import os
from datasets import load_dataset
from transformers import (
    RobertaConfig,
    RobertaTokenizerFast,
    RobertaForMaskedLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

# Paths
MODEL_DIR   = "SCI-ROBERTA-BYP"
CORPUS_FILE = "corpus2/corpus_tokenized_512.jsonl"
OUTPUT_DIR  = "sci-roberta-base"

# Tokenizer
tokenizer = RobertaTokenizerFast.from_pretrained(
    MODEL_DIR,
    bos_token="<s>",
    eos_token="</s>",
    sep_token="</s>",
    cls_token="<s>",
    mask_token="<mask>",
    pad_token="<pad>",
)

# Dataset (ya tokenizado)
# dataset = load_dataset("json", data_files={"train": CORPUS_FILE})["train"]
dataset = load_dataset(
    "json",
    data_files={"train": CORPUS_FILE},
    split="train",
    streaming=True,
    ignore_verifications=True
).shuffle(buffer_size=50_000, seed=42)


# Modelo
config = RobertaConfig(
    vocab_size=tokenizer.vocab_size,
    max_position_embeddings=514,
    num_attention_heads=12,
    num_hidden_layers=12,
    hidden_size=768,
    intermediate_size=3072,
    type_vocab_size=1,
    hidden_dropout_prob=0.1,
    attention_probs_dropout_prob=0.1
)
model = RobertaForMaskedLM(config)

# Data collator con máscara dinámica
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=True,
    mlm_probability=0.15,
    pad_to_multiple_of=512
)

# Argumentos de entrenamiento
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    overwrite_output_dir=True,
    max_steps=85_000,
    per_device_train_batch_size=48,
    gradient_accumulation_steps=8,
    learning_rate=9e-5,
    lr_scheduler_type="linear",
    warmup_steps=4_000,
    weight_decay=0.01,
    save_steps=5_000,
    save_total_limit=20,
    logging_steps=500,
    max_grad_norm=0.0,  
    evaluation_strategy="no",
    bf16=True,
    gradient_checkpointing=False,
    # optim="adamw_torch_fused",
    optim="adamw_torch", 
    adam_beta2=0.98,                
    adam_epsilon=1e-6,
    dataloader_num_workers=0,
    ddp_backend="nccl",
    ddp_find_unused_parameters=False,
    remove_unused_columns=False,
    report_to="tensorboard",
    logging_dir=os.path.join(OUTPUT_DIR, "logs")
)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    data_collator=data_collator,
)

trainer.train()

# Guardar modelo y tokenizador
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)