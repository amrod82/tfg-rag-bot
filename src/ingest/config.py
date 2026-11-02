from pathlib import Path

import yaml

def ruta_config(pdf, carpeta="config/ingest"):
    return Path(carpeta) / f"{Path(pdf).stem}.yaml"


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