"""
Corpus activo: qué juego (documentos, rutas y colección) usan la ingesta, el RAG y la evaluación.

Se elige con la variable de entorno CORPUS (por defecto, "tow"), que apunta a config/corpus/<CORPUS>.yaml.
"""
import os
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Dict, Optional

import yaml

from ingest.config import ruta_raiz

CORPUS_POR_DEFECTO = "tow"


@dataclass(frozen=True)
class Corpus:
    clave: str                 # nombre del fichero: "tow", "mansiones"
    nombre: str                # nombre del juego para los textos
    datos: str
    documentos: str
    ingest: str
    coleccion: str
    idioma_documentos: str = "en"
    atributos: Dict[str, str] = field(default_factory=dict)
    libros: Dict[str, str] = field(default_factory=dict)      # valor de "libro" en las preguntas → nombre del PDF
    preguntas: Dict[str, str] = field(default_factory=dict)   # conjunto → ruta del jsonl, desde la raíz del repositorio
    glosario: Optional[str] = None                            # YAML de términos (es → en); None = sin glosario (Mansiones)
    # Umbral de abstención propio del corpus (T13). Si falta, se usa recuperacion.umbral de rag.yaml.
    # Mansiones no traduce, las pregunta y documentos están en español, y el reranker puntúa distinto.
    umbral: Optional[float] = None
    ejemplo_en: Optional[str] = None
    ejemplo_es: Optional[str] = None


@cache
def corpus_activo() -> Corpus:
    clave = os.getenv("CORPUS") or CORPUS_POR_DEFECTO
    ruta = ruta_raiz() / "config" / "corpus" / f"{clave}.yaml"
    if not ruta.exists():
        raise FileNotFoundError(f"No existe el corpus '{clave}': falta {ruta}")
    return Corpus(clave=clave, **yaml.safe_load(ruta.read_text(encoding="utf-8")))


def ruta_datos(*partes: str) -> Path:
    """Ruta dentro de la carpeta de datos del corpus: ruta_datos("pdf") → data/pdf (tow)."""
    return ruta_raiz() / corpus_activo().datos / Path(*partes)


def todos_los_corpus() -> list[Corpus]:
    """Todos los corpus de config/corpus/ (para las salvaguardas de limpieza)."""
    carpeta = ruta_raiz() / "config" / "corpus"
    return [Corpus(clave=p.stem, **yaml.safe_load(p.read_text(encoding="utf-8")))
            for p in sorted(carpeta.glob("*.yaml"))]