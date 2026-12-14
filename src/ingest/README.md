# ingest

Convierte los PDF de reglas en fragmentos listos para indexar. Son cuatro pasos y cada uno lee
lo que deja el anterior:

```
PDF → explore → extract → verify → chunk → fragmentos/<pdf>.jsonl
```

Las rutas de datos dependen del corpus activo (variable `CORPUS`). Aquí se indican las de `tow`.

## Pasos de la ingesta

| Archivo | Comando | Qué hace | Salida |
|---|---|---|---|
| `explore.py` | `tfg-explore` | Analiza la maquetación de cada PDF: tamaños de letra, niveles de encabezado, cabeceras y pies repetidos, columnas, versión y desfase entre la página del PDF y la impresa. No repite el análisis si el PDF y sus metadatos no han cambiado. | `config/corpus/tow/ingest/<pdf>.yaml`, `data/exploracion/` |
| `extract.py` | `tfg-extract` | Extrae el texto en orden de lectura y lo clasifica en encabezados, párrafos, citas y tablas. Cada bloque lleva su página y su ruta de secciones. | `data/bloques/<pdf>.jsonl` |
| `verify.py` | `tfg-verify` | Comprueba la extracción contra el propio PDF: qué palabras faltan o sobran en cada página y si los marcadores aparecen como encabezados. No comprueba el orden. | `data/verificacion/` |
| `chunk.py` | `tfg-chunk` | Agrupa los bloques en fragmentos de hasta 600 tokens (solo los supera una tabla o un párrafo que ya sea mayor). Los reglamentos y libros de ejército se cortan por secciones y los FAQ por entrada (una pregunta o errata por fragmento). | `data/fragmentos/<pdf>.jsonl` |

## Ejecución y limpieza

| Archivo | Qué hace |
|---|---|
| `pipeline.py` | Comando `tfg-ingest`: ejecuta los cuatro pasos en orden. Si un PDF falla, sigue con los demás, y termina con código 1. |
| `__main__.py` | Permite lanzar lo mismo con `python -m ingest`. |
| `limpiar.py` | Comando `tfg-clean`: borra las salidas de la ingesta para repetirla desde cero. Sin `--si` solo muestra lo que borraría. Nunca toca los PDF, la evaluación, los override ni los datos de otro corpus. |

## Módulos de apoyo

| Archivo | Qué hace |
|---|---|
| `config.py` | Localiza la raíz del proyecto y carga la configuración de cada PDF: el YAML de `explore.py` con las correcciones del override encima. Define `LayoutConfig`, los parámetros para analizar la maquetación. |
| `corpus.py` | Elige el juego activo según `CORPUS` y lee `config/corpus/<CORPUS>.yaml`: datos, colección, idioma de los documentos, glosario, umbral de abstención propio (opcional) y preguntas. Lo usan también el RAG y la evaluación. |
| `resumen.py` | Escribe los informes en Markdown de la exploración: `resumen.md` por PDF y `resumen_general.md`. |
| `utils.py` | Funciones comunes: trazas, detección de negrita y cursiva, huella SHA-256, geometría de zonas y columnas, e id de los fragmentos. |
| `__init__.py` | Vacío: marca la carpeta como paquete. |
