"""Genera glosario.yaml a partir de fuente/*.txt y de los bloques.

Formato de cada línea de fuente:  en | es1; es2 | tipo | F | ctx1; ctx2 | flags
  F: C (traducción de la comunidad, se comprueba en el txt), J (uso_jugadores), P (propuesta)
  flags: D descartar, A ambiguo, E añadir el nombre inglés, n no añadirlo,
         c no subir a traduccion_comunidad aunque aparezca en el txt (coincidencia)
"""
import glob
import json
import re
import sys
from pathlib import Path

import yaml

BASE = Path(__file__).resolve().parent
TIPOS = {"atributo", "fase", "regla", "regla_especial", "movimiento", "combate", "disparo", "magia",
         "hechizo", "tipo_tropa", "formacion", "unidad", "objeto_magico", "equipo", "escenario", "otro"}
# bloques de libros de ejército: se añade el nombre inglés como forma (los jugadores lo usan)
BLOQUES_INGLES = {6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32}
# bloques del reglamento: si la primera forma aparece en el txt se marca traduccion_comunidad
BLOQUES_REGLAMENTO = {1, 2, 3, 4, 5, 18, 19, 20, 21}


def normalizar(s: str) -> str:
    s = s.replace("\r", "").replace("\xa0", " ").lower()
    s = s.replace("”", '"').replace("“", '"').replace("″", '"').replace("’", "'").replace("‘", "'")
    s = s.replace("…", "...")
    return re.sub(r"\s+", " ", s)


def texto_comunidad() -> str:
    return normalizar((BASE / "WARHAMMER TOW v5.pdf.txt").read_text(encoding="utf-8"))


def leer_bloques():
    bloques = {}
    for f in sorted(glob.glob(str(BASE / "bloques" / "bloque_*.txt"))):
        n = int(Path(f).stem.split("_")[1])
        lineas = Path(f).read_text(encoding="utf-8").splitlines()[1:]
        bloques[n] = [l.strip() for l in lineas if l.strip()]
    return bloques


def forma_ingles(en: str) -> str:
    s = re.sub(r"\s*\((?:X|\+X|-X|X\+|Signature Spell)\)", "", en)
    return s.replace("’", "'").lower().strip()


def leer_fuente():
    datos = {}
    for f in sorted(glob.glob(str(BASE / "fuente" / "*.txt"))):
        for num, linea in enumerate(Path(f).read_text(encoding="utf-8").splitlines(), 1):
            if not linea.strip() or linea.startswith("#"):
                continue
            partes = [p.strip() for p in linea.split("|")]
            if len(partes) != 6:
                sys.exit(f"{f}:{num}: se esperaban 6 campos: {linea}")
            en, es, tipo, fte, ctx, flags = partes
            if en in datos:
                sys.exit(f"{f}:{num}: término repetido en la fuente: {en}")
            datos[en] = dict(
                es=[x.strip() for x in es.split(";") if x.strip()],
                tipo=tipo, F=fte,
                ctx=[x.strip() for x in ctx.split(";") if x.strip()],
                flags=flags)
    return datos


def main():
    txt = texto_comunidad()
    bloques = leer_bloques()
    fuente = leer_fuente()
    encab = json.loads((BASE / "pares_encabezados.json").read_text(encoding="utf-8"))

    orden, bloque_de, otros = [], {}, {}
    for n in sorted(bloques):
        for t in bloques[n]:
            if t not in bloque_de:
                bloque_de[t] = n
                orden.append(t)
            else:
                otros.setdefault(t, []).append(n)

    faltan = [t for t in orden if t not in fuente]
    sobran = [t for t in fuente if t not in bloque_de]
    if sobran:
        print("SOBRAN en la fuente:", sobran)
    if faltan:
        print(f"FALTAN {len(faltan)} términos en la fuente, p. ej.: {faltan[:10]}")

    salida, avisos = [], []
    for en in orden:
        if en not in fuente:
            continue
        d = fuente[en]
        n = bloque_de[en]
        es = list(d["es"])
        if ("E" in d["flags"] or n in BLOQUES_INGLES) and "n" not in d["flags"]:
            fi = forma_ingles(en)
            if fi not in [x.lower() for x in es]:
                es.append(fi)
        es = list(dict.fromkeys(es))
        if d["tipo"] not in TIPOS:
            sys.exit(f"tipo no válido en {en}: {d['tipo']}")
        primera = normalizar(es[0])
        en_txt = primera in txt
        if d["F"] == "C":
            fuente_final = "traduccion_comunidad" if en_txt else "propuesta"
            if not en_txt:
                avisos.append(f"BAJA a propuesta (no está en el txt): {en} -> {es[0]}")
        elif d["F"] == "J":
            fuente_final = "uso_jugadores"
        elif d["F"] == "P":
            fuente_final = "propuesta"
        else:
            sys.exit(f"fuente no válida en {en}: {d['F']}")
        if (fuente_final != "traduccion_comunidad" and en_txt and "c" not in d["flags"]
                and (n in BLOQUES_REGLAMENTO or " " in primera)):
            fuente_final = "traduccion_comunidad"
            avisos.append(f"SUBE a traduccion_comunidad (está en el txt): {en} -> {es[0]}")
        e = {"en": en, "es": es, "tipo": d["tipo"], "fuente": fuente_final,
             "ambiguo": bool(d["ctx"]) or "A" in d["flags"]}
        if d["ctx"]:
            e["contexto"] = d["ctx"]
        e["bloque"] = n
        if en in otros:
            e["otros_bloques"] = otros[en]
        if "D" in d["flags"]:
            e["descartar"] = True
        salida.append(e)

    with open(BASE / "glosario.yaml", "w", encoding="utf-8") as f:
        f.write("# Glosario inglés -> español de Warhammer: The Old World (generado por build.py)\n")
        yaml.safe_dump(salida, f, allow_unicode=True, sort_keys=False, width=200, default_flow_style=None)
    for a in avisos:
        print(a)
    print(f"{len(salida)} entradas escritas en glosario.yaml")


if __name__ == "__main__":
    main()
