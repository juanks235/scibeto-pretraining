import os
from tokenizers import ByteLevelBPETokenizer
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
import shutil

TOKENIZER_PATH = "SCI-ROBERTA-BYP"
INPUT_FOLDER = "../data/deduplicated2"
OUTPUT_FOLDER = "corpus2"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

CHUNK_SIZES = [512]
MIN_TOKENS = 32
NUM_WORKERS = min(35, cpu_count())

tokenizer = None

def init_tokenizer():
    global tokenizer
    tokenizer = ByteLevelBPETokenizer(
        os.path.join(TOKENIZER_PATH, "vocab.json"),
        os.path.join(TOKENIZER_PATH, "merges.txt")
    )

def limpiar_y_agrupar_parrafos(texto):
    lineas = texto.splitlines()
    lineas_filtradas = [l.strip() for l in lineas if len(l.strip().split()) >= 5]
    return " ".join(lineas_filtradas)

def procesar_archivos(file_paths_and_worker_id):
    file_paths, worker_id = file_paths_and_worker_id
    tmp_outputs = {size: {
        "ids": open(f"{OUTPUT_FOLDER}/tmp_worker{worker_id}_{size}.txt", "w", encoding="utf-8"),
        "text": open(f"{OUTPUT_FOLDER}/tmp_worker{worker_id}_{size}_text.txt", "w", encoding="utf-8")
    } for size in CHUNK_SIZES}

    for path in file_paths:
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                raw_text = f.read().strip()
            if not raw_text:
                continue

            parrafo = limpiar_y_agrupar_parrafos(raw_text)
            encoding = tokenizer.encode(parrafo)
            ids = encoding.ids

            for chunk_size in CHUNK_SIZES:
                for i in range(0, len(ids), chunk_size):
                    chunk_ids = ids[i:i + chunk_size]
                    if len(chunk_ids) < MIN_TOKENS:
                        continue
                    tmp_outputs[chunk_size]["ids"].write(" ".join(map(str, chunk_ids)) + "\n")
                    decoded = tokenizer.decode(chunk_ids, skip_special_tokens=True)
                    tmp_outputs[chunk_size]["text"].write(decoded.replace("\n", " ").strip() + "\n")

        except Exception as e:
            print(f"Error en archivo {path}: {e}")

    # Cerrar archivos temporales
    for cfg in tmp_outputs.values():
        cfg["ids"].close()
        cfg["text"].close()

def merge_outputs(chunk_size, tipo):
    output_path = os.path.join(OUTPUT_FOLDER, f"corpus_tokenized_{chunk_size}{'_text' if tipo == 'text' else ''}.txt")
    with open(output_path, "w", encoding="utf-8") as out_f:
        for w in range(NUM_WORKERS):
            tmp_path = os.path.join(OUTPUT_FOLDER, f"tmp_worker{w}_{chunk_size}{'_text' if tipo == 'text' else ''}.txt")
            with open(tmp_path, "r", encoding="utf-8") as in_f:
                shutil.copyfileobj(in_f, out_f)
            os.remove(tmp_path)

def main():
    print("Recolectando archivos .txt...")
    all_files = []
    for root, _, files in os.walk(INPUT_FOLDER):
        for file in files:
            if file.endswith(".txt"):
                all_files.append(os.path.join(root, file))

    print(f"{len(all_files)} archivos encontrados.")
    # Dividir archivos en lotes por trabajador
    chunk_size = (len(all_files) + NUM_WORKERS - 1) // NUM_WORKERS
    file_chunks = [(all_files[i:i + chunk_size], idx) for idx, i in enumerate(range(0, len(all_files), chunk_size))]

    print(f"Procesando en paralelo con {NUM_WORKERS} procesos...")
    with Pool(processes=NUM_WORKERS, initializer=init_tokenizer) as pool:
        list(tqdm(pool.imap(procesar_archivos, file_chunks), total=len(file_chunks)))

    print("Uniendo archivos temporales...")
    import shutil
    for chunk_size in CHUNK_SIZES:
        merge_outputs(chunk_size, "ids")
        merge_outputs(chunk_size, "text")

    print("Corpus tokenizado completo generado.")

if __name__ == "__main__":
    main()