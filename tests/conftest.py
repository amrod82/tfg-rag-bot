"""
Fixtures y utilidades comunes para los tests de ingesta y recuperación.
"""
from dataclasses import dataclass
from typing import List
from unittest.mock import MagicMock
import pytest


@dataclass
class EncodingResult:
    ids: List[int]


class DummyTokenizer:
    """Tokenizador ligero para tests sin depender de descargas de modelos."""
    def encode(self, text: str, add_special_tokens: bool = False):
        tokens = [hash(word) % 10000 for word in text.split()]
        return EncodingResult(ids=tokens)

    def encode_batch(self, texts: List[str], add_special_tokens: bool = False):
        return [self.encode(t, add_special_tokens=add_special_tokens) for t in texts]


@pytest.fixture
def dummy_tokenizer():
    return DummyTokenizer()


@pytest.fixture
def muestra_bloques():
    """Ejemplo de bloques extraídos simulando una página de reglas."""
    return [
        {
            "pdf": "Warhammer The Old World - Rulebook.pdf",
            "orden": 0,
            "pagina_pdf": 10,
            "pagina_impresa": 9,
            "tipo": "encabezado",
            "nivel": 1,
            "texto": "Movement Phase",
            "bbox": [50.0, 50.0, 200.0, 70.0],
            "cursiva": False,
            "negrita_inicial": True,
            "ruta": ["Movement Phase"],
            "n_tokens": 5,
        },
        {
            "pdf": "Warhammer The Old World - Rulebook.pdf",
            "orden": 1,
            "pagina_pdf": 10,
            "pagina_impresa": 9,
            "tipo": "parrafo",
            "nivel": None,
            "texto": "Units move during the movement phase following basic rules.",
            "bbox": [50.0, 80.0, 250.0, 120.0],
            "cursiva": False,
            "negrita_inicial": False,
            "ruta": ["Movement Phase"],
            "n_tokens": 12,
        },
        {
            "pdf": "Warhammer The Old World - Rulebook.pdf",
            "orden": 2,
            "pagina_pdf": 10,
            "pagina_impresa": 9,
            "tipo": "encabezado",
            "nivel": 2,
            "texto": "Compulsory Moves",
            "bbox": [50.0, 130.0, 180.0, 145.0],
            "cursiva": False,
            "negrita_inicial": True,
            "ruta": ["Movement Phase", "Compulsory Moves"],
            "n_tokens": 4,
        },
        {
            "pdf": "Warhammer The Old World - Rulebook.pdf",
            "orden": 3,
            "pagina_pdf": 10,
            "pagina_impresa": 9,
            "tipo": "parrafo",
            "nivel": None,
            "texto": "Fleeing units must move immediately.",
            "bbox": [50.0, 150.0, 250.0, 180.0],
            "cursiva": False,
            "negrita_inicial": False,
            "ruta": ["Movement Phase", "Compulsory Moves"],
            "n_tokens": 8,
        },
    ]


@pytest.fixture
def muestra_faq_bloques():
    """Ejemplo de bloques de FAQ con preguntas y correcciones."""
    return [
        {
            "pdf": "Warhammer The Old World - FAQ y Erratas.pdf",
            "orden": 0,
            "pagina_pdf": 1,
            "pagina_impresa": 1,
            "tipo": "encabezado",
            "nivel": 1,
            "texto": "General Questions",
            "bbox": [50.0, 40.0, 200.0, 60.0],
            "cursiva": False,
            "negrita_inicial": True,
            "ruta": ["General Questions"],
            "n_tokens": 4,
        },
        {
            "pdf": "Warhammer The Old World - FAQ y Erratas.pdf",
            "orden": 1,
            "pagina_pdf": 1,
            "pagina_impresa": 1,
            "tipo": "parrafo",
            "nivel": None,
            "texto": "Q: Can a unit charge through difficult terrain without penalty?",
            "bbox": [50.0, 70.0, 250.0, 100.0],
            "cursiva": False,
            "negrita_inicial": True,
            "ruta": ["General Questions"],
            "n_tokens": 15,
        },
        {
            "pdf": "Warhammer The Old World - FAQ y Erratas.pdf",
            "orden": 2,
            "pagina_pdf": 1,
            "pagina_impresa": 1,
            "tipo": "parrafo",
            "nivel": None,
            "texto": "A: No, the standard movement penalties apply.",
            "bbox": [50.0, 105.0, 250.0, 125.0],
            "cursiva": False,
            "negrita_inicial": False,
            "ruta": ["General Questions"],
            "n_tokens": 10,
        },
        {
            "pdf": "Warhammer The Old World - FAQ y Erratas.pdf",
            "orden": 3,
            "pagina_pdf": 1,
            "pagina_impresa": 1,
            "tipo": "parrafo",
            "nivel": None,
            "texto": "*Pillar of Fire: Change the third sentence of the spell effect.",
            "bbox": [50.0, 135.0, 250.0, 160.0],
            "cursiva": False,
            "negrita_inicial": True,
            "ruta": ["General Questions"],
            "n_tokens": 14,
        },
    ]
