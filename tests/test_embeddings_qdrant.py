"""
Pruebas unitarias para embeddings.config, embeddings.qdrant y embeddings.embeddings.
"""
import json
from unittest.mock import MagicMock, patch
import numpy as np
import pytest

from qdrant_client import models

from embeddings.config import EmbeddingsConfig, LlmConfig, QdrantConfig, RagConfig, RecuperacionConfig
from embeddings.qdrant import (
    CAMPOS,
    _asegurar_coleccion,
    crear_puntos,
    subir_puntos,
)
from embeddings.embeddings import CAMPOS_PAYLOAD, crear_embeddings


def test_rag_config_dataclasses():
    emb_cfg = EmbeddingsConfig(modelo="test-model", dimension=768)
    assert emb_cfg.modelo == "test-model"
    assert emb_cfg.dimension == 768
    assert emb_cfg.dispositivo == "cuda"
    assert emb_cfg.batch_size == 32

    qd_cfg = QdrantConfig(url="http://localhost:6333", coleccion="test-col")
    assert qd_cfg.distancia == "cosine"

    rag_cfg = RagConfig(embeddings=emb_cfg, qdrant=qd_cfg, llm=LlmConfig(), recuperacion=RecuperacionConfig())
    assert rag_cfg.embeddings.modelo == "test-model"
    assert rag_cfg.qdrant.coleccion == "test-col"


def config_falsa(embeddings: EmbeddingsConfig, qdrant: QdrantConfig) -> RagConfig:
    """RagConfig para los tests: llm y recuperacion con sus valores por defecto."""
    return RagConfig(embeddings=embeddings, qdrant=qdrant,
                     llm=LlmConfig(), recuperacion=RecuperacionConfig())


def test_crear_puntos():
    vector_np = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
    lista_embeddings = [
        {
            "id": "uuid-1234",
            "vector": vector_np,
            "texto_embed": "Texto completo para embedding",
            "documento": "Rulebook.pdf",
            "seccion": ["Movement"],
            "seccion_txt": "Movement",
            "pagina_inicio": 10,
            "pagina_fin": 12,
            "texto": "Regla de movimiento",
        }
    ]

    puntos = crear_puntos(lista_embeddings)
    assert len(puntos) == 1
    p = puntos[0]

    assert p.id == "uuid-1234"
    assert isinstance(p.vector, list)
    assert len(p.vector) == 4
    # "id", "vector" y "texto_embed" deben excluirse del payload
    assert "id" not in p.payload
    assert "vector" not in p.payload
    assert "texto_embed" not in p.payload
    # El resto de campos se conservan en el payload
    assert p.payload["documento"] == "Rulebook.pdf"
    assert p.payload["pagina_inicio"] == 10
    assert p.payload["texto"] == "Regla de movimiento"


def test_asegurar_coleccion_crea_nueva():
    mock_qdrant = MagicMock()
    mock_qdrant.collection_exists.return_value = False

    fake_rag_config = config_falsa(
        EmbeddingsConfig(modelo="m", dimension=1024),
        QdrantConfig(url="http://fake", coleccion="mi_coleccion"),
    )

    with patch("embeddings.qdrant.cargar_config_rag", return_value=fake_rag_config):
        _asegurar_coleccion(mock_qdrant)

    # Debe crear la colección con la dimensión y distancia configuradas
    mock_qdrant.create_collection.assert_called_once()
    args, kwargs = mock_qdrant.create_collection.call_args
    assert kwargs["collection_name"] == "mi_coleccion"
    assert kwargs["vectors_config"].size == 1024
    assert kwargs["vectors_config"].distance == models.Distance.COSINE

    # Debe crear un índice por cada campo definido en CAMPOS
    assert mock_qdrant.create_payload_index.call_count == len(CAMPOS)


def test_asegurar_coleccion_existente_dimension_correcta():
    mock_qdrant = MagicMock()
    mock_qdrant.collection_exists.return_value = True

    mock_info = MagicMock()
    mock_info.config.params.vectors.size = 1024
    mock_qdrant.get_collection.return_value = mock_info

    fake_rag_config = config_falsa(
        EmbeddingsConfig(modelo="m", dimension=1024),
        QdrantConfig(url="http://fake", coleccion="mi_coleccion"),
    )

    with patch("embeddings.qdrant.cargar_config_rag", return_value=fake_rag_config):
        # No debe lanzar error ni crear colección
        _asegurar_coleccion(mock_qdrant)

    mock_qdrant.create_collection.assert_not_called()


def test_asegurar_coleccion_existente_dimension_incompatible():
    mock_qdrant = MagicMock()
    mock_qdrant.collection_exists.return_value = True

    mock_info = MagicMock()
    mock_info.config.params.vectors.size = 768  # diferente de 1024
    mock_qdrant.get_collection.return_value = mock_info

    fake_rag_config = config_falsa(
        EmbeddingsConfig(modelo="m", dimension=1024),
        QdrantConfig(url="http://fake", coleccion="mi_coleccion"),
    )

    with patch("embeddings.qdrant.cargar_config_rag", return_value=fake_rag_config):
        with pytest.raises(ValueError, match="tiene vectores de 768 y config/rag.yaml dice 1024"):
            _asegurar_coleccion(mock_qdrant)


def test_subir_puntos():
    mock_qdrant = MagicMock()
    vector_np = np.array([0.1, 0.2], dtype=np.float32)

    lista_embeddings = [
        {
            "id": "1",
            "documento": "Rulebook.pdf",
            "vector": vector_np,
            "texto": "R1",
            "texto_embed": "R1",
        },
        {
            "id": "2",
            "documento": "Rulebook.pdf",
            "vector": vector_np,
            "texto": "R2",
            "texto_embed": "R2",
        },
    ]

    fake_rag_config = config_falsa(
        EmbeddingsConfig(modelo="m", dimension=2),
        QdrantConfig(url="http://fake", coleccion="tow-col"),
    )

    with patch("embeddings.qdrant.cargar_config_rag", return_value=fake_rag_config):
        subir_puntos(lista_embeddings, mock_qdrant)

    # Debe borrar previamente los puntos del documento
    mock_qdrant.delete.assert_called_once()
    # Y subir los puntos preparados
    mock_qdrant.upload_points.assert_called_once()
    assert mock_qdrant.upload_points.call_args[0][0] == "tow-col"


def test_crear_embeddings(tmp_path):
    # Crear un JSONL temporal de fragmentos
    archivo_fragmentos = tmp_path / "test_fragments.jsonl"
    frag_1 = {
        "id": "frag-1",
        "documento": "Doc1.pdf",
        "version": "1.0",
        "tipo_documento": "reglamento",
        "tipo": "texto",
        "tiene_tabla": False,
        "seccion": ["Movement"],
        "seccion_txt": "Movement",
        "pagina_inicio": 5,
        "pagina_fin": 6,
        "orden_inicio": 1,
        "orden_fin": 2,
        "n_tokens": 20,
        "texto": "Fragment text",
        "texto_embed": "Movement\n\nFragment text",
    }
    archivo_fragmentos.write_text(json.dumps(frag_1) + "\n", encoding="utf-8")

    # Mock del modelo de embeddings
    mock_model = MagicMock()
    mock_model.encode.return_value = [np.array([0.5, 0.5], dtype=np.float32)]

    fake_rag_config = config_falsa(
        EmbeddingsConfig(modelo="test-model", dimension=2),
        QdrantConfig(url="http://fake", coleccion="test"),
    )

    with patch("embeddings.embeddings.cargar_config_rag", return_value=fake_rag_config):
        resultado = crear_embeddings(
            ruta=archivo_fragmentos,
            lista_embeddings=[],
            embedding_model=mock_model,
            fecha="2026-11-20T23:00:00",
        )

    assert len(resultado) == 1
    punto = resultado[0]
    assert punto["id"] == "frag-1"
    assert punto["documento"] == "Doc1.pdf"
    assert punto["modelo_embeddings"] == "test-model"
    assert punto["fecha"] == "2026-11-20T23:00:00"
    assert np.allclose(punto["vector"], [0.5, 0.5])
