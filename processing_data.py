import os
import ftfy
import fasttext
import re
import unicodedata
from pandarallel import pandarallel
from tqdm import tqdm
import pandas as pd
import unicodedata


num_procesos = 32
# num_procesos = 2
pandarallel.initialize(nb_workers=num_procesos, progress_bar=True)

modelo_fasttext = fasttext.load_model('../fasttest/lid.176.bin')

def arreglar_encoding(texto):
    return ftfy.fix_text(texto)

def normalizar_caracteres_matematicos(texto):
    return ''.join(unicodedata.normalize('NFKD', c) if 'MATHEMATICAL' in unicodedata.name(c, '') else c for c in texto)

def es_texto_valido(texto):
    return len(texto) > 300  # Filtrar textos muy cortos

def es_espanol(texto, modelo_fasttext):
    muestra = texto[:10000].replace("\n", " ")
    if len(muestra) < 100:
        umbral = 0.5  # menos estricto para textos cortos
    else:
        umbral = 0.8
    etiqueta, probabilidad = modelo_fasttext.predict(muestra)
    return etiqueta[0] == "__label__es" and probabilidad[0] > umbral


def eliminar_abstract_oraciones(texto, modelo_fasttext):
    # separa en oraciones (incluye acentos, mayúsculas, etc.)
    oraciones = re.split(r'(?<=[\.!?])\s+', texto)
    resultado = []
    modo_filtrado = False

    for oracion in oraciones:
        if re.search(r'\bAbstract\b', oracion, re.IGNORECASE):
            modo_filtrado = True
            continue
        if not modo_filtrado:
            resultado.append(oracion)
        else:
            if es_espanol(oracion, modelo_fasttext):
                resultado.append(oracion)
                modo_filtrado = False
    return " ".join(resultado)


def eliminar_abstract(texto, modelo_fasttext, min_bloques=6):
    # Split por párrafos (dobles saltos)
    bloques = re.split(r'\n\s*\n+', texto)
    
    # Si hay muy pocos bloques, cae en el método por oraciones
    if len(bloques) <= min_bloques:
        return eliminar_abstract_oraciones(texto, modelo_fasttext)
    
    resultado = []
    patrones = [r"\bAbstract\b", r"\bABSTRACT\b"]
    modo_filtrado = False

    for bloque in bloques:
        bloque_limpio = bloque.strip()

        # Inicio de Abstract
        if any(re.search(p, bloque_limpio, re.IGNORECASE) for p in patrones):
            modo_filtrado = True
            continue

        if modo_filtrado:
            # descarta bloques no-español
            if not es_espanol(bloque_limpio, modelo_fasttext):
                continue
            else:
                modo_filtrado = False

        resultado.append(bloque)

    return "\n\n".join(resultado)


#def eliminar_abstract(texto, modelo_fasttext):
#    patrones = [r"\bAbstract\b", r"\bABSTRACT\b"]
#    for patron in patrones:
#        match = re.search(patron, texto, re.IGNORECASE)
#        if match:
#            inicio_abstract = match.start()
#            resto_texto = texto[inicio_abstract:]
#            if not es_espanol(resto_texto, modelo_fasttext):
#                return texto[:inicio_abstract]
#    parrafos = texto.split("\n")
#    parrafos_filtrados = [p for p in parrafos if es_espanol(p, modelo_fasttext)]
#    return "\n".join(parrafos_filtrados)


def filtrar_bibliografia(texto, modelo_fasttext):
    patron_bibliografia = r"\b(Bibliografía|Referencias|References)\b"
    match = re.search(patron_bibliografia, texto, re.IGNORECASE)
    
    if match:
        inicio_biblio = match.start()
        texto_principal = texto[:inicio_biblio]
        bibliografia = texto[inicio_biblio:]
        lineas_biblio = bibliografia.split("\n")
        lineas_filtradas = []

        for linea in lineas_biblio:
            if len(linea.strip()) < 5:
                continue
            if es_espanol(linea, modelo_fasttext):  
                lineas_filtradas.append(linea)
            elif re.search(r"[A-Z][a-z]+ et al\.|DOI|arXiv|Vol\.|pp\.|ISBN", linea):
                lineas_filtradas.append(linea) 
        
        return texto_principal + "\n\n" + "\n".join(lineas_filtradas)

    return texto

def limpiar_texto(texto):
    # Reemplaza múltiples saltos de línea por doble salto (párrafo)
    texto = re.sub(r'\n{2,}', '\n\n', texto)
    texto = re.sub(r'[ \t]+', ' ', texto) 

    simbolos_validos = "πΩμβγδλθρσφ"
    texto = re.sub(fr"[^\n0-9A-Za-zÁÉÍÓÚáéíóúñÑüÜ{simbolos_validos}.,!?;:\-\s]", "", texto, flags=re.UNICODE)
    
    # Revision de este paso
    # texto = re.sub(r'[^\x00-\x7F¡¿€£¥°μ·±²³§©®™✓•≤≥÷×]', '', texto)
    return texto.strip()

def procesar_archivo(archivo):
    input_path = os.path.join(input_folder, archivo)
    output_path = os.path.join(output_folder, archivo)

    with open(input_path, 'r', encoding='utf-8', errors='replace') as f:
        texto = f.read().strip()

    texto = arreglar_encoding(texto)
    texto = unicodedata.normalize("NFKC", texto)
    texto = normalizar_caracteres_matematicos(texto)
    texto = eliminar_abstract(texto, modelo_fasttext)

    #texto = filtrar_bibliografia(texto, modelo_fasttext)
    texto = limpiar_texto(texto)

    if not es_texto_valido(texto) or not es_espanol(texto, modelo_fasttext):
        return None  

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(texto)

    return archivo  

def run_batch(folder_pairs):
    for input_folder, output_folder in folder_pairs:
        print(f"\n📂 Procesando: {input_folder}")
        if not os.path.exists(output_folder):
            os.makedirs(output_folder)
        archivos = [f for f in os.listdir(input_folder) if f.endswith('.txt')]
        df = pd.DataFrame({"archivo": archivos}) 
        df["resultado"] = df["archivo"].parallel_apply(procesar_archivo)
        procesados = df["resultado"].notna().sum()
        print(f"Archivos procesados: {procesados}")
        
        
if __name__ == "__main__":
    carpetas = [
        ('../data/raw/libreria_rosario_txt', '../data/clean2/libreria_rosario_txt'),
        ('../data/raw/libreria_unal_txt', '../data/clean2/libreria_unal_txt'),
        ('../data/raw/uniandes_txt', '../data/clean2/uniandes_txt'),
        ('../data/raw/libreria_javeriana_txt', '../data/clean2/libreria_javeriana_txt'),
        ('../data/raw/estatutos_tributarios', '../data/clean2/estatutos_tributarios'),
        ('../data/raw/works3', '../data/clean2/works3'),
        ('../data/raw/works2', '../data/clean2/works2'),
        ('../data/raw/works', '../data/clean2/works'),
        ('../data/raw/extra', '../data/clean2/extra'),
    ]
    run_batch(carpetas)