import os
from tokenizers import ByteLevelBPETokenizer
import json
os.environ["TOKENIZERS_PARALLELISM"] = "true"

base_folder = "../data/deduplicated2"
all_text_files = []
for root, dirs, files in os.walk(base_folder):
    for file in files:
        if file.endswith(".txt"):
            all_text_files.append(os.path.join(root, file))
    
# Train tokenizer
tokenizer_nuevo = ByteLevelBPETokenizer()

tokenizer_nuevo.train(
    files=all_text_files,
    vocab_size=50262,
    min_frequency=2,
    special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>"]
)

# Save it
output_dir = "SCI-ROBERTA-BYP"
os.makedirs(output_dir, exist_ok=True)
tokenizer_nuevo.save_model(output_dir)
tokenizer_nuevo.save(os.path.join(output_dir, "tokenizer.json"))

tokenizer_config = {
    "add_prefix_space": True,
    "bos_token": "<s>",
    "eos_token": "</s>",
    "unk_token": "<unk>",
    "pad_token": "<pad>",
    "mask_token": "<mask>"
}

special_tokens_map = {
    "bos_token": "<s>",
    "eos_token": "</s>",
    "unk_token": "<unk>",
    "pad_token": "<pad>",
    "mask_token": "<mask>"
}

with open(os.path.join(output_dir, "tokenizer_config.json"), "w", encoding="utf-8") as f:
    json.dump(tokenizer_config, f, ensure_ascii=False, indent=2)

with open(os.path.join(output_dir, "special_tokens_map.json"), "w", encoding="utf-8") as f:
    json.dump(special_tokens_map, f, ensure_ascii=False, indent=2)
    
print("Tokenizador entrenado y guardado en SCI-ROBERTA-BYP")