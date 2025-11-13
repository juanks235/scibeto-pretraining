import os
import hashlib
import shutil
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
from collections import defaultdict

ORIG_DIR = "../data/clean2"
DEST_DIR = "../data/deduplicated2"
LOG_PATH = "deduplicated_log2.tsv"

def get_all_txt_files(base_path):
    txt_files = []
    for root, _, files in os.walk(base_path):
        for f in files:
            if f.endswith(".txt"):
                txt_files.append(os.path.join(root, f))
    return txt_files

def hash_file(filepath):
    """Compute SHA256 hash of file contents."""
    hasher = hashlib.sha256()
    try:
        with open(filepath, 'rb') as f:
            while chunk := f.read(8192):
                hasher.update(chunk)
        return filepath, hasher.hexdigest()
    except Exception as e:
        return filepath, None

def copy_file(args):
    src_path, dest_path = args
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    shutil.copyfile(src_path, dest_path)

def main():
    print("Recolectando archivos...")
    files = get_all_txt_files(ORIG_DIR)

    print("Calculando hashes...")
    with Pool(cpu_count()) as pool:
        hash_results = list(tqdm(pool.imap(hash_file, files), total=len(files)))

    hash_results = [(fp, h) for fp, h in hash_results if h is not None]

    hash_to_files = defaultdict(list)
    for filepath, file_hash in hash_results:
        hash_to_files[file_hash].append(filepath)

    copy_jobs = []
    dedup_log = []

    for file_hash, paths in hash_to_files.items():
        paths.sort()  # orden alfabético para consistencia
        kept = paths[0]
        rel_path = os.path.relpath(kept, ORIG_DIR)
        dest_path = os.path.join(DEST_DIR, rel_path)
        copy_jobs.append((kept, dest_path))

        # Guardar log
        dedup_log.append({
            "hash": file_hash,
            "kept": kept,
            "duplicates": "; ".join(paths[1:]) if len(paths) > 1 else ""
        })

    print(f"Copiando {len(copy_jobs)} archivos únicos a {DEST_DIR}...")
    with Pool(processes=min(cpu_count(), 40)) as pool:
        list(tqdm(pool.imap_unordered(copy_file, copy_jobs), total=len(copy_jobs)))

    print(f"Guardando log de deduplicación en {LOG_PATH}...")
    with open(LOG_PATH, 'w', encoding='utf-8') as f:
        f.write("hash\tkept\tduplicates\n")
        for entry in dedup_log:
            f.write(f"{entry['hash']}\t{entry['kept']}\t{entry['duplicates']}\n")

    print("Deduplicación completa.")

if __name__ == "__main__":
    main()