# imports
import pandas as pd
import numpy as np
import nltk
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import matplotlib.pyplot as plt
nltk.download('punkt')
nltk.download('stopwords')
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer
from nltk.tokenize import word_tokenize

# carga de datos
dataset = load_dataset("wilfredomartel/small-spanish-legal-dataset", split="train")
df = pd.DataFrame(dataset)

# modelo semantico
modelo_semantico = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')

# corpus
corpus_original = df['pos'].explode().dropna().unique()
print(f"Total de documentos en el corpus: {len(corpus_original)}")

# cargar embeddings hechos
try:
    doc_embeddings = np.load('embeddings_semanticos.npy')
    print("Embeddings semánticos cargados desde archivo.")
except FileNotFoundError:
    print("Generando embeddings (esto puede tardar)...")
    doc_embeddings = modelo_semantico.encode(corpus_original, show_progress_bar=True)

# TF-IDF
stemmer = nltk.SnowballStemmer("spanish")
stop_words_es = set(stopwords.words("spanish"))

def preprocesar_texto(texto):
    texto_minusculas = texto.lower()
    tokens = word_tokenize(texto_minusculas, language='spanish')
    tokens_limpios = []
    for palabra in tokens:
        if palabra.isalpha():
            if palabra not in stop_words_es:
                palabra_raiz = stemmer.stem(palabra)
                tokens_limpios.append(palabra_raiz)
    return " ".join(tokens_limpios)

corpus_original = df['pos'].explode().dropna().unique()
corpus_limpio = [preprocesar_texto(texto) for texto in corpus_original]

vectorizer = TfidfVectorizer()
matriz_tfidf = vectorizer.fit_transform(corpus_limpio)
print("Dimensiones TF-IDF:", matriz_tfidf.shape)


# --- Función Auxiliar para calcular las 4 métricas ---
def calcular_metricas_lista(rankings, k=5):
    """
    Calcula las 4 métricas a partir de una lista de rankings.
    rankings: lista de posiciones donde se encontró el documento correcto (0 si no se encontró).
    """
    # 1. Precision@k (En single-label, es "Success@k": ¿Lo encontramos?)
    p_at_k = np.mean([1 if 0 < r <= k else 0 for r in rankings])
    
    # 2. Recall@k (Igual a P@k en este dataset porque solo hay 1 respuesta correcta)
    r_at_k = np.mean([1 if 0 < r <= k else 0 for r in rankings])
    
    # 3. MRR (Mean Reciprocal Rank)
    mrr = np.mean([1/r if r > 0 else 0 for r in rankings])
    
    # 4. MAP (Mean Average Precision) - En single-label equivale a MRR
    map_score = np.mean([1/r if r > 0 else 0 for r in rankings])
    
    return p_at_k, r_at_k, mrr, map_score

# Evaluar modelos
def evaluar_modelos(num_muestras=100):
    print(f"--- Iniciando Evaluación Completa con {num_muestras} consultas ---")
    
    # Listas para guardar los rankings (en qué posición apareció el correcto)
    rankings_sem = []
    rankings_tfidf = []
    
    muestra = df.sample(num_muestras, random_state=42)
    
    for i, row in muestra.iterrows():
        query = row['query']
        correct_doc = row['pos'][0] 
        
        # --- A. BÚSQUEDA SEMÁNTICA ---
        q_emb = modelo_semantico.encode([query])
        sim_sem = cosine_similarity(q_emb, doc_embeddings).flatten()
        top_sem_idx = sim_sem.argsort()[-5:][::-1] # Top 5
        
        rank = 0
        for r, idx in enumerate(top_sem_idx, start=1):
            if corpus_original[idx] == correct_doc:
                rank = r
                break
        rankings_sem.append(rank)

        # --- B. BÚSQUEDA TF-IDF ---
        q_clean = preprocesar_texto(query)
        q_vec = vectorizer.transform([q_clean])
        sim_tfidf = cosine_similarity(q_vec, matriz_tfidf).flatten()
        top_tfidf_idx = sim_tfidf.argsort()[-5:][::-1] # Top 5
        
        rank = 0
        for r, idx in enumerate(top_tfidf_idx, start=1):
            if corpus_original[idx] == correct_doc:
                rank = r
                break
        rankings_tfidf.append(rank)

    # Calcular métricas finales usando la función auxiliar
    p5_sem, r5_sem, mrr_sem, map_sem = calcular_metricas_lista(rankings_sem, k=5)
    p5_tfidf, r5_tfidf, mrr_tfidf, map_tfidf = calcular_metricas_lista(rankings_tfidf, k=5)

    results = {
        'TF-IDF': {
            'Precision@5': p5_tfidf,
            'Recall@5': r5_tfidf,
            'MRR': mrr_tfidf,
            'MAP': map_tfidf
        },
        'Semántico': {
            'Precision@5': p5_sem,
            'Recall@5': r5_sem,
            'MRR': mrr_sem,
            'MAP': map_sem
        }
    }
    return results

    
# ejecución y gráficos
# 200 para prueba rápida, 1000 para final
resultados = evaluar_modelos(num_muestras=200)

print("\nResultados Finales:")
print(pd.DataFrame(resultados).T)

# Crear Gráfico
df_res = pd.DataFrame(resultados).T
ax = df_res.plot(kind='bar', figsize=(10, 6), rot=0)
plt.title("Comparación de Rendimiento: TF-IDF vs. Semántico (Transformers)")
plt.ylabel("Puntaje (0-1)")
plt.ylim(0, 1.1)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.legend(loc='lower right')

# guardar gráfico
plt.savefig('comparacion_modelos.png')
plt.show()

def calculate_recall_at_k(retrieved_docs, relevant_docs, k):
    """
    Calcula si al menos uno de los documentos relevantes está en el top K recuperado.
    retrieved_docs: Lista de textos/IDs recuperados por el modelo (ordenados por relevancia).
    relevant_docs: Lista de textos/IDs que son la respuesta correcta (Ground Truth).
    k: Corte (ej. 5, 10).
    """
    # Cortamos la lista recuperada hasta K
    top_k = retrieved_docs[:k]
    
    # Verificamos si hay intersección entre lo recuperado y lo relevante
    # (Usamos sets para búsqueda rápida)
    relevant_set = set(relevant_docs)
    matches = [doc for doc in top_k if doc in relevant_set]
    
    # En este caso binario (encontró o no), retornamos 1 si hay match, 0 si no.
    return 1 if len(matches) > 0 else 0