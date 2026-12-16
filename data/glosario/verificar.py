"""Verifica glosario.yaml.

Uso:  python3 verificar.py [--corregir]
Con --corregir baja a "propuesta" las entradas traduccion_comunidad cuya primera forma no está en el txt.
"""
import glob
import json
import re
import sys
from collections import Counter
from pathlib import Path

import yaml

BASE = Path(__file__).resolve().parent
TIPOS = {"atributo", "fase", "regla", "regla_especial", "movimiento", "combate", "disparo", "magia",
         "hechizo", "tipo_tropa", "formacion", "unidad", "objeto_magico", "equipo", "escenario", "otro"}
FUENTES = {"traduccion_comunidad", "uso_jugadores", "propuesta"}
CAMPOS = {"en", "es", "tipo", "fuente", "ambiguo", "contexto", "bloque", "otros_bloques", "descartar"}
SIGLAS = {"HA", "HP", "LDV", "BSB", "PV", "D6"}
# claves de pares_encabezados.json que no coinciden literalmente con el término del bloque
ALIAS = {"reserve movement": "reserve move", "veterans": "veteran"}


def normalizar(s: str) -> str:
    s = s.replace("\r", "").replace("\xa0", " ").lower()
    s = s.replace("”", '"').replace("“", '"').replace("″", '"').replace("’", "'").replace("‘", "'")
    s = s.replace("…", "...")
    return re.sub(r"\s+", " ", s)


def clave_en(s: str) -> str:
    s = re.sub(r"\s*\((?:x|\+x|-x|x\+)\)", "", s.lower().replace("’", "'")).strip()
    return ALIAS.get(s, s)


def forma_encabezado(s: str) -> str:
    return re.sub(r"\s*\((?:X|\+X|-X|X\+)\)", "", s).strip().lower()


def main():
    corregir = "--corregir" in sys.argv
    errores, avisos = [], []

    # 1. YAML válido
    ruta = BASE / "glosario.yaml"
    try:
        glos = yaml.safe_load(ruta.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        print("ERROR: YAML no válido:", e)
        return 1
    if not isinstance(glos, list):
        print("ERROR: el YAML no es una lista")
        return 1
    print(f"[ok] YAML válido: {len(glos)} entradas")

    # 2. bloques: una entrada por término, ni faltan ni sobran
    bloques = {}
    for f in sorted(glob.glob(str(BASE / "bloques" / "bloque_*.txt"))):
        n = int(Path(f).stem.split("_")[1])
        bloques[n] = [l.strip() for l in Path(f).read_text(encoding="utf-8").splitlines()[1:] if l.strip()]
    primer_bloque, todos_bloques = {}, {}
    for n in sorted(bloques):
        for t in bloques[n]:
            primer_bloque.setdefault(t, n)
            todos_bloques.setdefault(t, []).append(n)

    cuenta = Counter(e.get("en") for e in glos)
    dup = [k for k, v in cuenta.items() if v > 1]
    if dup:
        errores.append(f"'en' duplicados: {dup}")
    ens = set(cuenta)
    faltan = [t for t in primer_bloque if t not in ens]
    sobran = [t for t in ens if t not in primer_bloque]
    if faltan:
        errores.append(f"faltan {len(faltan)} términos: {faltan[:20]}")
    if sobran:
        errores.append(f"sobran {len(sobran)} entradas: {sobran[:20]}")
    total_lineas = sum(len(v) for v in bloques.values())
    print(f"[..] bloques: {len(bloques)}, términos (con repeticiones entre bloques): {total_lineas}, "
          f"únicos: {len(primer_bloque)}")

    txt = normalizar((BASE / "WARHAMMER TOW v5.pdf.txt").read_text(encoding="utf-8"))
    bajadas = 0
    for e in glos:
        en = e.get("en", "?")
        extra = set(e) - CAMPOS
        if extra:
            errores.append(f"{en}: campos desconocidos {extra}")
        if e.get("tipo") not in TIPOS:
            errores.append(f"{en}: tipo no válido {e.get('tipo')}")
        if e.get("fuente") not in FUENTES:
            errores.append(f"{en}: fuente no válida {e.get('fuente')}")
        if not isinstance(e.get("ambiguo"), bool):
            errores.append(f"{en}: ambiguo no es booleano")
        if e.get("ambiguo") and not e.get("contexto"):
            errores.append(f"{en}: ambiguo sin contexto")
        if e.get("contexto") and not e.get("ambiguo"):
            errores.append(f"{en}: contexto sin ambiguo: true")
        if en in primer_bloque:
            if e.get("bloque") != primer_bloque[en]:
                errores.append(f"{en}: bloque {e.get('bloque')} != {primer_bloque[en]}")
            otros = todos_bloques[en][1:]
            if (e.get("otros_bloques") or []) != otros:
                errores.append(f"{en}: otros_bloques {e.get('otros_bloques')} != {otros}")
        es = e.get("es")
        if not isinstance(es, list) or not es:
            errores.append(f"{en}: 'es' vacío o no es lista")
            continue
        for f in es:
            if not isinstance(f, str) or not f.strip():
                errores.append(f"{en}: forma 'es' vacía")
            elif f != f.lower() and f not in SIGLAS:
                errores.append(f"{en}: forma no está en minúsculas: {f}")
        if len(set(es)) != len(es):
            errores.append(f"{en}: formas repetidas en 'es'")
        if e.get("fuente") == "traduccion_comunidad" and normalizar(es[0]) not in txt:
            if corregir:
                e["fuente"] = "propuesta"
                bajadas += 1
            else:
                errores.append(f"{en}: traduccion_comunidad pero '{es[0]}' no aparece en el txt")

    # 3. pares_encabezados.json: su forma va la primera
    encab = json.loads((BASE / "pares_encabezados.json").read_text(encoding="utf-8"))
    por_clave = {}
    for e in glos:
        por_clave.setdefault(clave_en(e["en"]), []).append(e)
    ok_enc = 0
    for k, v in encab.items():
        entradas = por_clave.get(clave_en(k))
        if not entradas:
            errores.append(f"encabezado sin entrada en el glosario: {k}")
            continue
        esperado = forma_encabezado(v[0])
        for e in entradas:
            if e["es"][0] != esperado:
                errores.append(f"encabezado {k}: primera forma '{e['es'][0]}' != '{esperado}'")
            else:
                ok_enc += 1
    print(f"[..] pares_encabezados: {len(encab)} claves, {ok_enc} entradas con la forma correcta en primer lugar")

    if corregir and bajadas:
        with open(ruta, "w", encoding="utf-8") as f:
            f.write("# Glosario inglés -> español de Warhammer: The Old World (generado por build.py)\n")
            yaml.safe_dump(glos, f, allow_unicode=True, sort_keys=False, width=200, default_flow_style=None)
        print(f"[fix] {bajadas} entradas bajadas a propuesta")

    # resumen
    fuentes = Counter(e["fuente"] for e in glos)
    print("[..] por fuente:", dict(fuentes))
    print("[..] descartar:", sum(1 for e in glos if e.get("descartar")),
          "| ambiguos:", sum(1 for e in glos if e.get("ambiguo")))
    print("[..] por bloque:", dict(sorted(Counter(e["bloque"] for e in glos).items())))

    for a in avisos:
        print("AVISO:", a)
    if errores:
        for x in errores:
            print("ERROR:", x)
        print(f"FALLA: {len(errores)} errores")
        return 1
    print("OK: todas las comprobaciones pasan")
    return 0


if __name__ == "__main__":
    sys.exit(main())
