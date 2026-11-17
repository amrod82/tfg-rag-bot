from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml


@dataclass
class LayoutConfig:
    zona_margen: float = 0.12
    repeticion_min: float = 0.3
    paginas_muestra: int = 15
    forzar: bool = False
    volcar_imagenes: bool = False
    negrita_flag: int = 1 << 4
    cursiva_flag: int = 1 << 1


def ruta_config(pdf, carpeta="config/ingest"):
    return ruta_raiz() / carpeta / f"{Path(pdf).stem}.yaml"

def ruta_override(pdf, carpeta="config/ingest/override"):
    return ruta_raiz() / carpeta / f"{Path(pdf).stem}.override.yaml"


def ruta_raiz():
    """Devuelve la ruta raíz del proyecto."""
    return Path(__file__).resolve().parents[2]


def pagina_excluida(numero_pdf, config):
    """True si la página (numerada desde 1 en el PDF) cae en paginas_excluidas, que va en páginas impresas."""
    impresa = numero_pdf + config.get("desfase_pagina_impresa", 0)
    return any(a <= impresa <= b for a, b in config.get("paginas_excluidas", []))


def fusionar(base, cambios):
    """Aplica cambios encima de base; los diccionarios se fusionan clave a clave."""
    resultado = dict(base)

    for clave, valor in cambios.items():
        if isinstance(valor, dict) and isinstance(resultado.get(clave), dict):
            resultado[clave] = fusionar(resultado[clave], valor)
        else:
            resultado[clave] = valor

    return resultado


def cargar_config(pdf, carpeta="config/ingest"):
    """Devuelve la configuración de un PDF. Falla si aún no se ha explorado."""
    base_ruta = ruta_config(pdf, carpeta)
    override_ruta = ruta_override(pdf)

    if not base_ruta.exists():
        raise FileNotFoundError(f"Falta {base_ruta}: ejecuta antes python -m ingest.explore")

    config = yaml.safe_load(base_ruta.read_text(encoding="utf-8")) or {}
    
    if override_ruta.exists():
        override = yaml.safe_load(override_ruta.read_text(encoding="utf-8")) or {}
        config = fusionar(config, override)
        config["override"] = str(override_ruta)

    return config


def cargar_documento(pdf: Path, archivo: str = "config/documentos.yaml") -> Dict[str, Any]:
    ruta = ruta_raiz() / archivo
    if not ruta.exists():
        return {}
    datos = yaml.safe_load(ruta.read_text(encoding="utf-8")) or {}
    return datos.get(Path(pdf).name, {})