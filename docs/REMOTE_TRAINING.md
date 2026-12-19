# Entrenamiento remoto en RunPod: estado y notas

Estado a 2026-12-18. Lo que existe, lo que falta y lo que se decide **al probar**, no antes.
Cada afirmación dice si está **medida**, **verificada en código** o es **supuesto**.

## Qué existe (todo en `feature_pipeline_hub`, con tests)

| Pieza | Dónde | Hace |
|---|---|---|
| Config | `domain/remote_config.py` | `RemoteRunConfig` estricto, sin secretos (solo nombres de variables de entorno y rutas) |
| Preflight | `application/remote_preflight.py`, `infrastructure/remote_checks.py` | Niveles config → local → red (solo lectura); se detiene en el primer fallo |
| CLI | `cli/remote.py` | `init` (asistente) y `validate [--offline]` |
| Empaquetado | `infrastructure/remote_package.py` | Lista blanca (imágenes + captions), manifiesto con SHA-256, cifrado `age` en streaming, clave efímera por run |
| Salida | `infrastructure/remote_output.py` | El pod sella a tu clave **pública**; local verifica tamaño/hash antes de descifrar y no deja nada si falla |
| Pod | `pod/entrypoint.py`, `pod/model_plan.py`, `pod/network_probe.py` | Descifra, sondea red, descarga por etapas, precache, train, sella y borra siempre |

```bash
cd feature_pipeline_hub
uv run python -m feature_pipeline.cli.remote init remote.toml
uv run python -m feature_pipeline.cli.remote validate remote.toml
```

## Todavía NO existe

- **Orquestador local**: crear el pod por API, subir el código y el dataset por SSH, enviar el envelope por stdin, descargar, llamar a `receive_output`, destruir el pod y confirmar por API. Los comandos `run` y `sweep` no están.
- **Arranque mínimo del pod**: script que instala dependencias y lanza el entrypoint, y un archivo de dependencias con hashes.
- **Informe de entorno del pod** (torch/CUDA, `sm_120`, Python, GPU, disco, `/dev/shm`).
- **Borrado del text encoder tras el precache** y **sellado selectivo de checkpoints** (opciones de disco/descarga, ver abajo).

## Decisiones tomadas

- Modelos desde Hugging Face en cada run; nada de modelos en la imagen. Los repos son los que la app ya usa: `diffusers/LTX-2.3-Diffusers` y `AcademiaSD/LTX23_NF4`.
- Imagen **mínima**: código por SSH (~4 MB, con verificación de hash) y dependencias instaladas al arrancar. Sin Docker local ni registro privado por ahora.
- El dataset se cifra con una clave `age` **efímera por run** (viaja por stdin al pod); el resultado se cifra a tu clave pública, que es la única que lo abre.
- El pod siempre sella y borra (éxito, fallo, plazo agotado o excepción). Si falla, devuelve el último checkpoint y los logs.
- Autodestrucción en capas: temporizador dentro del pod que detiene el entrenamiento, vigilante local que destruye por API y, si RunPod lo permite, una clave acotada (**sin verificar**).

## Medidas (datos reales de esta máquina y de la API de HF)

- Modelo: base 101,3 GB + NF4 `weights/` 5,8 GB. Con el filtrado por etapas: **~107 GB** (la app actual baja ~115 GB).
- Caché: ~**385 MB por imagen** (casi todo `prompt_root_0.pt`, independiente de la resolución); latente a 512² ≈ 2 MB.
- Salida: ~352 MB por checkpoint (rank 48) → ~11 checkpoints ≈ 4 GB, más ~1 GB de `resume_checkpoint` y optimizador.
- Disco del pod (40 imágenes): ~132 GB; (65): ~141 GB; (100): ~155 GB. **200 GB recomendado.** Sin el text encoder tras el precache, ~85 GB.
- Venv local: 7,4 GB, de los que 6,3 GB son `torch` + `nvidia` + `triton`; el resto, 1,2 GB; el código propio, ~4 MB.
- Disco local libre al medir: 179 GB.

## Lo que leen los workers (verificado en código)

- Precache: carga el pipeline con `transformer=None`; lee el `text_encoder` base (48,7 GB, lo cuantiza a 4 bit al cargar), connectors, VAE, vocoder y tokenizer.
- Train: lee el transformer base (solo por su estructura; luego lo sobrescribe el NF4), connectors y `weights/` NF4. No usa text encoder ni VAE con `preview_every=0`.
- `text_encoder_NF4/` (7,8 GB) no lo lee ninguno.
- Ambos workers llaman a `ensure_ltx23_model_downloaded`: si faltan `model_index.json` o `index.json` descargan **todo sin filtrar**. Por eso la etapa 1 trae los dos.

## Escalera de pruebas (cambiar una sola variable cada vez)

1. **GPU Ada** (p. ej. RTX 4090, misma arquitectura que la 4070 Ti), **el mismo venv exacto** (`torch 2.14.1+cu126`), ajustes de 12 GB activos, `smoke`, datos sintéticos. Valida la tubería entera sin incógnitas de cómputo.
2. **RTX 5090**, mismas versiones pero `torch`/`torchvision` en build **cu128**, mismos ajustes. Valida solo Blackwell.
3. **RTX 5090**, `low_vram_12gb=false` y `activation_offload=false`. Mide velocidad y VRAM.
4. **Run completo** con datos reales, solo tras pasar 1-3.

Las ruedas de PyTorch traen su propio CUDA: la versión de CUDA de la imagen base importa poco mientras el driver del host la soporte.

## Abierto: se decide con las pruebas

| Duda | Cómo se decide |
|---|---|
| Imagen base: `runpod/pytorch:3.1.0-cu1320-torch280-ubuntu2404` y variantes (CUDA 12.8.1 / 12.9.0 / 13.1.0 / 13.2.0). Preferencia: **12.8.1** (mínimo para Blackwell; más hosts; menos riesgo con `bitsandbytes`) | Paso 2 |
| `torch 2.8.0` de la imagen **frente a `2.14.1`** del venv (¿funcionan los workers con la 2.8?) | Paso 2 |
| ¿Existe `torch 2.14.1` para CUDA 12.8? | Mirar el índice de PyTorch al llegar al paso 2 |
| `bitsandbytes 0.49.2` y `sageattention` en `sm_120` | Paso 2 |
| Python 3.12 (Ubuntu 24.04) frente a 3.13 del venv | Paso 1 |
| Velocidad real de descarga de RunPod (no hay cifra publicada; informes de 6 a ~100+ Mbps) | Sondeo del pod; ajustar `min_download_mbps` (200) y `max_download_fraction` (0,4), **valores puestos sin base empírica** |
| Disponibilidad y precio de GPU (4090/5090) en Secure Cloud | Consola de RunPod |
| ¿Cuenta la imagen dentro del disco de contenedor? | Primer pod |
| Tamaño de `/dev/shm` del pod (aquí va el dataset descifrado) | Informe de entorno |
| ¿Permite RunPod una API key acotada a un pod? | Documentación / consola |
| Repo privado de HF: **ya no hace falta** (el NF4 está en HF); queda confirmar acceso con tu token | `validate` |
| Partes del dataset que no deben salir de tu máquina | Decisión tuya; `dataset.exclude` lo soporta |

## Dónde ajustar cada cosa

| Quiero cambiar… | Tocar |
|---|---|
| Imagen base, precio, tope de horas, disco, umbrales de red | `[runpod]` en `remote.toml` |
| Repos de HF | `[huggingface] repos` |
| Hiperparámetros y los flags de 12 GB | `[training]` (se valida con `LTX23TrainingConfig`) |
| Qué se descarga en cada etapa | `pod/model_plan.py` (una función por etapa) |
| Qué sale de tu máquina | `remote_package.list_dataset_files` y `[dataset] exclude` |
| Qué vuelve del pod | `remote_output.select_output_files` (`RESULT_SUFFIXES`, `LOG_SUFFIXES`) |
| Plazo y tiempo de gracia del entrenador | `[runpod] max_runtime_hours`; `INTERRUPT_GRACE_SECONDS` en `pod/entrypoint.py` |

## Límites que siguen vigentes

- RunPod no ofrece cómputo confidencial: mientras entrena, los datos están descifrados en la memoria y el disco del host. Secure Cloud reduce el riesgo, no lo elimina.
- Esto **reduce** la exposición; no la garantiza.
- Nada de lo del pod se ha ejecutado contra RunPod, HF ni `age` reales: los tests usan sustitutos. El test con `age` real se omite si no está instalado.
- `remote.toml` lleva rutas tuyas (no secretos). Está en `.gitignore`.
