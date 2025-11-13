import os
# from datasets import load_dataset
from datasets import load_dataset, load_from_disk

from transformers import (
    RobertaConfig,
    RobertaTokenizerFast,
    RobertaForMaskedLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments
)
import torch, transformers
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cuda.enable_flash_sdp(True)
# transformers.utils.logging.set_verbosity_error() 

# Paths
MODEL_DIR   = "SCI-ROBERTA-BYP"
CORPUS_FILE = "corpus2/corpus_tokenized_512.jsonl"
OUTPUT_DIR  = "sci-roberta-large"
ARROW_DIR = "corpus2/corpus_arrow"  

# Tokenizer
tokenizer = RobertaTokenizerFast.from_pretrained(
    MODEL_DIR,
    bos_token="<s>",
    eos_token="</s>",
    sep_token="</s>",
    cls_token="<s>",
    mask_token="<mask>",
    pad_token="<pad>"
)

# Dataset (ya tokenizado)
# dataset = load_dataset("json", data_files={"train": CORPUS_FILE})["train"]
if not os.path.exists(ARROW_DIR):
    raw = load_dataset(
        "json",
        data_files=CORPUS_FILE,
        split="train",
        ignore_verifications=True,
    )
    raw.save_to_disk(ARROW_DIR)             

dataset = load_from_disk(ARROW_DIR)   
dataset = dataset.shuffle(seed=444)
dataset.set_format("torch")     


# Modelo
config = RobertaConfig(
    vocab_size=tokenizer.vocab_size,
    max_position_embeddings=514,
    num_hidden_layers=24,         
    num_attention_heads=16,       
    hidden_size=1024,
    intermediate_size=4096,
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
    #max_steps=159_600,
    max_steps=92_000,
    per_device_train_batch_size=24,
    gradient_accumulation_steps=22,
    learning_rate=2.5e-4,
    lr_scheduler_type="linear",
    # warmup_steps=9_600,
    warmup_steps=5_600,
    weight_decay=0.01,
    save_steps=5_000,
    save_total_limit=30,
    logging_steps=500,
    max_grad_norm=0.0,  
    evaluation_strategy="no",
    bf16=True,
    gradient_checkpointing=False,
    optim="adamw_torch", 
    adam_beta2=0.98,                
    adam_epsilon=1e-6,
    # dataloader_num_workers=0,
    dataloader_num_workers=32,
    dataloader_pin_memory=True,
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