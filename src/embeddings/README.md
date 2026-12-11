# embeddings

Calcula los vectores de los fragmentos y los guarda en Qdrant. También contiene la configuración
general del RAG y la conexión con Qdrant, que usan `rag`, `eval` y `bot`.

```
fragmentos/*.jsonl → embeddings.py (bge-m3) → qdrant.py → colección del corpus
```

| Archivo | Qué hace |
|---|---|
| `config.py` | Lee `config/rag.yaml` y lo convierte en un `RagConfig`, con una sección por componente (embeddings, Qdrant, LLM, recuperación, reranker y juez). `QDRANT_URL` y `OLLAMA_HOST` sustituyen a las URL del fichero, y la colección sale del corpus activo. |
| `embeddings.py` | Comando `tfg-embeddings`: codifica el campo `texto_embed` de cada fragmento, sube los puntos a Qdrant y avisa si el total de la colección no coincide con el de fragmentos. |
| `qdrant.py` | Conecta con Qdrant (necesita `QDRANT_API_KEY`), crea la colección y sus índices si no existen, y falla si la dimensión de los vectores no es la configurada. Al subir un documento borra antes sus puntos anteriores. |
| `__init__.py` | Vacío: marca la carpeta como paquete. |
