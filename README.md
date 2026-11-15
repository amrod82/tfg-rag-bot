## Instalación

Requiere Python 3.10. Desde la raíz del proyecto:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
```

| Para qué | Comando |
|---|---|
| Solo ingesta | `pip install -e .` |
| Ingesta y tests | `pip install -e ".[dev]"` |
| Proyecto completo (embeddings, base vectorial) | `pip install -e ".[dev,rag]"` |

La instalación debe ser editable (`-e`): el código localiza `data/` y `config/`
a partir de su propia ubicación en `src/`.

Sin GPU, instala antes torch para CPU:
`pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu`