from typing import Any, Dict, List, Tuple
from pathlib import Path
import yaml
import logging
from collections import Counter
from datetime import datetime

logger = logging.getLogger(__name__)

def _contar_bloques(bloques_x0: List[Tuple[float, float]]) -> Tuple[int, int, int]:
    """Bloques estrechos a la izquierda, a la derecha y bloques a todo el ancho."""
    estrechos = [x0 for x0, ancho in bloques_x0 if ancho < 0.55]
    izq = sum(1 for x0 in estrechos if x0 < 0.45)
    return izq, len(estrechos) - izq, len(bloques_x0) - len(estrechos)
 
 
def _propuesta_tamano(tam: float, negrita: bool, cuerpo: float, niveles: List[float]) -> str:
    """Interpretación de un tamaño de letra para la tabla del resumen."""
    if tam in niveles:
        return f"encabezado nivel {niveles.index(tam) + 1}"
    if tam == cuerpo:
        return "cuerpo (¿subtítulo o término?)" if negrita else "cuerpo"
    if tam < cuerpo:
        return "pequeño: ¿pies, notas, tablas?"
    return "grande poco usado"
 
 
def escribir_resumen(
    ruta: Path,
    toc: list,
    n_paginas: int,
    analisis: Dict[str, Any],
    config_datos: Dict[str, Any],
    directorio_salida: Path,
    repeticion_min: float,
) -> Path:
    """Escribe resumen.md: lo detectado en el PDF, para revisarlo antes de fiarse del yaml."""
    caracteres: Counter = analisis["caracteres"]
    total = sum(caracteres.values()) or 1
    cuerpo = config_datos["cuerpo_pt"]
    niveles = list(config_datos["encabezados_pt"].values())
    izq, der, anchos = _contar_bloques(analisis["bloques_x0"])
 
    lineas: List[str] = [
        f"# Exploración de {ruta.name}",
        "",
        f"- Páginas: {n_paginas} · tamaño {config_datos['ancho_pagina_pt']} x {config_datos['alto_pagina_pt']} pt",
        f"- Perfil de maquetación: `{config_datos['perfil']}`",
        f"- Páginas sin texto (¿escaneadas?): {config_datos['paginas_sin_texto'] or 'ninguna'}",
        "",
        "## Marcadores",
        "",
    ]
    if toc:
        lineas.append(f"Tiene {len(toc)} entradas. Son la mejor fuente para la ruta de secciones. Primeras:")
        lineas += ["", "```"] + [f"{'  ' * (nivel - 1)}{titulo}  (p. {pag})" for nivel, titulo, pag in toc[:40]] + ["```"]
    else:
        lineas.append("No tiene. La ruta de secciones saldrá de los tamaños de letra.")
 
    lineas += [
        "",
        "## Tamaños de letra",
        "",
        f"Cuerpo de texto: **{cuerpo} pt** (el tamaño con más caracteres).",
        "",
        "| Tamaño pt | Negrita | % caracteres | Propuesta | Ejemplos |",
        "|---|---|---|---|---|",
    ]
    for (tam, negrita), n in sorted(caracteres.items(), key=lambda kv: (-kv[0][0], not kv[0][1])):
        if n < 5:
            continue
        ejemplos = " · ".join(e.replace("|", "/") for e in analisis["ejemplos"][(tam, negrita)][:3])
        lineas.append(
            f"| {tam} | {'sí' if negrita else ''} | {100 * n / total:.1f} | "
            f"{_propuesta_tamano(tam, negrita, cuerpo, niveles)} | {ejemplos} |"
        )
    lineas += ["", "Fuentes más usadas: " + ", ".join(f"{f} {t} pt" for (f, t), _ in analisis["fuentes"].most_common(8))]
 
    lineas += ["", "## Cabeceras y pies repetidos", ""]
    for nombre, repetidas in (("Arriba", analisis["repetidas_arriba"]), ("Abajo", analisis["repetidas_abajo"])):
        if repetidas:
            lineas.append(f"{nombre} (texto normalizado · páginas en que aparece):")
            lineas += [f"- `{t[:60]}` · {n}" for t, n in sorted(repetidas.items(), key=lambda kv: -kv[1])[:10]]
        else:
            lineas.append(f"{nombre}: nada se repite en el {repeticion_min:.0%} de las páginas.")
        lineas.append("")
    if analisis["numeros_pie"]:
        lineas += [
            f"Número de página impreso en {len(analisis['numeros_pie'])} páginas. "
            f"Página impresa = página del PDF {config_datos['desfase_pagina_impresa']:+d}.",
            "",
        ]
 
    lineas += [
        "## Columnas",
        "",
        f"Bloques estrechos a la izquierda: {izq} · a la derecha: {der} · a todo el ancho: {anchos}.",
        f"Detectado: {'dos columnas' if config_datos['dos_columnas'] else 'una columna'}.",
        "",
        "## Configuración generada",
        "",
        "Si algo de lo de arriba no cuadra, corrige solo esa clave en el override.",
        "",
        "```yaml",
        yaml.safe_dump(config_datos, allow_unicode=True, sort_keys=False).strip(),
        "```",
        "",
    ]
 
    destino = directorio_salida / ruta.stem / "resumen.md"
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text("\n".join(lineas), encoding="utf-8")
    logger.info("Resumen guardado en %s", destino)
    return destino
 
 
def escribir_resumen_general(resultados: List[Dict[str, Any]], directorio_salida: Path) -> Path:
    """Una fila por PDF, agrupadas por perfil: basta revisar un resumen.md de cada perfil."""
    lineas: List[str] = [
        f"# Exploración de los PDF ({datetime.now():%d/%m/%Y %H:%M})",
        "",
        "Los PDF con el mismo perfil comparten plantilla: revisa el resumen.md de uno de cada perfil.",
        "",
        "| Perfil | PDF | Estado | Páginas | Cuerpo pt | Encabezados pt | 2 col. | Marcadores | Desfase pág. |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(resultados, key=lambda r: (r.get("perfil", ""), r["pdf"])):
        encabezados = ", ".join(str(t) for t in (r.get("encabezados_pt") or {}).values())
        lineas.append(
            f"| `{r.get('perfil', '–')}` | {r['pdf']} | {r['estado']} | {r.get('paginas', '–')} | "
            f"{r.get('cuerpo_pt', '–')} | {encabezados} | {'sí' if r.get('dos_columnas') else 'no'} | "
            f"{'sí' if r.get('usar_marcadores') else 'no'} | {r.get('desfase_pagina_impresa', 0):+d} |"
        )
 
    destino = directorio_salida / "resumen_general.md"
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    logger.info("Resumen general guardado en %s", destino)
    return destino