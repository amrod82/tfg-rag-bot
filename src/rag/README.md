# rag

Responde a una pregunta con los fragmentos indexados. Es el núcleo del asistente, común a la
línea de comandos, el bot y la evaluación.

```
pregunta → recuperacion (Qdrant + reranker) → prompt → generar (Ollama) → validar → formato
```

Si ningún fragmento alcanza `recuperacion.umbral`, se responde que no se encuentra sin llamar al LLM.

| Archivo | Qué hace |
|---|---|
| `servicio.py` | Encadena todas las etapas en `responder()` y devuelve el registro de la consulta: respuesta, candidatos, citas y tiempos. `guardar_registro()` lo añade a `data/logs/consultas.jsonl`. |
| `recuperacion.py` | Carga los modelos, codifica la pregunta, busca los candidatos en Qdrant, los reordena con el reranker (con fusión RRF si está configurada) y se queda con los `top_k`. |
| `prompt.py` | Construye los mensajes para el LLM: las instrucciones, los fragmentos etiquetados (`[F1]`, `[F2]`…) y la pregunta. Convierte las tablas de perfiles en texto para que el modelo las lea mejor. |
| `generar.py` | Llama al LLM en Ollama. Le obliga a devolver JSON y a citar solo etiquetas que estén en el prompt. Devuelve también tiempos y tokens. |
| `esquema.py` | Define con Pydantic la salida del LLM (`RespuestaReglas`): `respuesta` y `citas`. |
| `validar.py` | Comprueba la salida del LLM: descarta las citas inválidas y, si el JSON es incorrecto o no queda ninguna cita, devuelve la respuesta de "no encontrado". Traduce las etiquetas a documento y página. |
| `formato.py` | Da formato al texto que ve el usuario: la respuesta y sus fuentes. |
| `cli.py` | Comando `tfg-ask`: lee la pregunta y las opciones, llama a `servicio.py` e imprime la respuesta. |
| `__init__.py` | Vacío: marca la carpeta como paquete. |
