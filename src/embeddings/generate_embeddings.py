import logging
import warnings

import transformers

# Avisos de transformers: dtype de Flash Attention, conversión a bfloat16, tokens PAD/EOS.
transformers.logging.set_verbosity_error()

# Aviso del orden de columnas de sentence-transformers.
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)

# Avisos de Flash Attention 4 al compilar sus kernels (aux_data ... JitArgument).
warnings.filterwarnings("ignore", message=r"Argument aux_data", category=UserWarning)

from datasets import load_dataset
import torch
from sentence_transformers import SentenceTransformer

embedding_model = SentenceTransformer(
     "Qwen/Qwen3-Embedding-4B",
     model_kwargs={"attn_implementation": "flash_attention_4", "dtype": torch.float16, "device_map": "auto"},
     processor_kwargs={"padding_side": "left"},
)

from sentence_transformers.sentence_transformer.evaluation import EmbeddingSimilarityEvaluator

# Create an embedding similarity evaluator for stsb
val_sts = load_dataset('nyu-mll/glue', 'stsb', split='validation')
evaluator = EmbeddingSimilarityEvaluator(
    sentences1=val_sts["sentence1"],
    sentences2=val_sts["sentence2"],
    scores=[score/5 for score in val_sts["label"]],
    main_similarity="cosine",
)

with torch.autocast("cuda", dtype=torch.bfloat16):
    print(evaluator(embedding_model))

# The queries and documents to embed
#queries = [
#    "What is the capital of China?",
#    "Explain gravity",
#]
#documents = [
#    "The capital of China is Beijing.",
#    "Gravity is a force that attracts two bodies towards each other. It gives weight to physical objects and is responsible for the movement of planets around the sun.",
#]


#query_embeddings = embedding_model.encode(queries, prompt_name="query")
#document_embeddings = embedding_model.encode(documents)

#similarity = embedding_model.similarity(query_embeddings, document_embeddings)
#print(similarity)

import json
from pathlib import Path

ruta = Path("data/bloques/Warhammer The Old World - Rulebook.jsonl")
with ruta.open(encoding="utf-8") as f:
    registros = [json.loads(l) for l in f if l.strip()]

textos = [r["texto"] for r in registros]
embeddings = embedding_model.encode(textos, batch_size=32, show_progress_bar=True, normalize_embeddings=True)

print(f"Embeddings shape: {embeddings.shape}")

query = embedding_model.encode("When a unit wheels, do you have to measure the curvature of its movement?", prompt_name="query")
similarities = embedding_model.similarity(query, embeddings)

for i, sim in enumerate(similarities):
    print(f"Similarity with text {i}: {sim:.4f}")
