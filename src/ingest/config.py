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


def ruta_raiz():
    """Devuelve la ruta raíz del proyecto."""
    return Path(__file__).resolve().parents[2]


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

    if not base_ruta.exists():
        raise FileNotFoundError(f"Falta {base_ruta}: ejecuta antes python -m ingest.explore")

    config = yaml.safe_load(base_ruta.read_text(encoding="utf-8")) or {}
    
    override = base_ruta.with_name(base_ruta.stem + ".override.yaml")

    if override.exists():
        config = fusionar(config, yaml.safe_load(override.read_text(encoding="utf-8")) or {})
        config["override"] = str(override)

    return config


def cargar_documento(pdf: Path, archivo: str = "config/documentos.yaml") -> Dict[str, Any]:
    ruta = ruta_raiz() / archivo
    if not ruta.exists():
        return {}
    datos = yaml.safe_load(ruta.read_text(encoding="utf-8")) or {}
    return datos.get(Path(pdf).name, {})