# eval

Mide la calidad del sistema. Las preguntas están en la carpeta `eval/` de la raíz (cada corpus
indica las suyas en su YAML) y los resultados se guardan en `data/eval/` (la del corpus activo).
Cada archivo se lanza con `python -m eval.<nombre>`.

## Recuperación: ¿se encuentra la página correcta?

| Archivo | Qué hace | Salida |
|---|---|---|
| `recuperacion.py` | Comprueba si la página esperada está entre los 10 primeros fragmentos, sin contar los FAQ. Calcula hit@1, 3, 5 y 10 y MRR, y muestra las preguntas falladas. Con `--rerank` incluye el reranker. | `recuperacion_reglas.json` |
| `g0.py` | Compara el sistema con G0, un RAG genérico de referencia: trozos fijos de 500 tokens y búsqueda por coseno. Mide hit@1, hit@5 y MRR de los dos. | `g0.json` |
| `expansion.py` | Mide si añadir a la pregunta los términos del glosario en inglés mejora la búsqueda (hit@1, hit@5 y MRR frente a la pregunta sola y a la original en inglés). | `expansion.json` |
| `umbral.py` | Ayuda a elegir `recuperacion.umbral`: para cada valor muestra cuántas preguntas válidas se conservan y cuántas de fuera de dominio se rechazan. Busca como el bot, con la pregunta y su traducción. | `umbral.json` |

`recuperacion.py`, `g0.py` y `expansion.py` buscan con la pregunta tal cual, sin traducción.

## Respuestas: ¿es correcto lo que contesta?

Se ejecutan en este orden, todos sobre el JSON que genera el primero:

| Archivo | Qué hace | Salida |
|---|---|---|
| `respuestas.py` | Responde todas las preguntas con el RAG completo. En las del FAQ excluye los FAQ del índice, salvo con `--incluir-faq`. | `respuestas_<modelo>_<idioma>.json` |
| `juez.py` | Un LLM compara cada respuesta con la de referencia y le pone nota: 0 incorrecta, 1 parcial, 2 correcta. Solo juzga las pendientes, así que se puede retomar. | El mismo JSON |
| `informe.py` | Resume las métricas: preguntas respondidas, citas correctas, abstención, notas del juez y latencia. | Por pantalla |
| `validacion.py` | Valida al juez: `exportar` crea una muestra para puntuarla a mano y `comparar` calcula el acuerdo con el juez (kappa de Cohen). | `validacion_manual.csv` |

`__init__.py` está vacío: marca la carpeta como paquete.
