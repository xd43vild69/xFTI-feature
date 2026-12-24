# Entrenamiento remoto en RunPod: estado y notas

Estado a 2026-12-18. Lo que existe, lo que falta y lo que se decide **al probar**, no antes.
Cada afirmación dice si está **medida**, **verificada en código** o es **supuesto**.

## Qué existe (todo en `feature_pipeline_hub`, con tests)

| Pieza | Dónde | Hace |
|---|---|---|
| Config | `domain/remote_config.py` | `RemoteRunConfig` estricto, sin secretos (solo nombres de variables de entorno y rutas) |
| Preflight | `application/remote_preflight.py`, `infrastructure/remote_checks.py` | Niveles config → local → red (solo lectura); se detiene en el primer fallo |
| CLI | `cli/remote.py` | `init` (asistente rápido: solo pregunta las carpetas la primera vez y las recuerda en `~/.xfti/defaults.toml`; `--advanced` pregunta todo, `--full` para un run real, `--dataset`/`--output` para cambiar carpetas), `validate [--offline]` y `dry-run` (valida y muestra qué se subiría y el coste máximo) |
| Empaquetado | `infrastructure/remote_package.py` | Lista blanca (imágenes + captions), manifiesto con SHA-256, cifrado `age` en streaming, clave efímera por run |
| Salida | `infrastructure/remote_output.py` | El pod sella a tu clave **pública**; local verifica tamaño/hash antes de descifrar y no deja nada si falla |
| Pod | `pod/entrypoint.py`, `pod/model_plan.py`, `pod/network_probe.py`, `pod/env_report.py` | Informa y juzga el entorno, descifra, sondea red, descarga por etapas, precache, train, sella y borra siempre |
| Código del pod | `infrastructure/remote_code_bundle.py` | Tar determinista de una lista blanca (~180 KB, 27 archivos) con su SHA-256 |
| Arranque | `feature_pipeline_hub/pod_runtime/bootstrap.sh`, `ensure_age.sh`, `requirements.txt` | `ensure_age.sh` instala `age` si falta (la imagen no lo trae) y para si no puede; luego crea el venv e instala dependencias; todo lo que cambia entre pruebas es una variable |

```bash
cd feature_pipeline_hub
uv run python -m feature_pipeline.cli.remote init remote.toml
uv run python -m feature_pipeline.cli.remote validate remote.toml
```

## Orquestador local: esquema base hecho, adaptadores reales NO

`feature_pipeline/orchestrator/` está escrito contra dos interfaces (`RunpodClient`, `RemoteSession` en `interfaces.py`) y probado con un pod simulado que ejecuta el **entrypoint real** en proceso (`tests/orchestrator/`). Tiene: `run.py` (empaquetar → pod → subir → bootstrap → entrypoint → descargar → verificar → destruir y confirmar, con reintentos ante salida 4/5 o pod que no arranca), `sweep.py`, `watchdog.py` (hilo local que destruye al plazo), `destroy.py`, `audit.py` (registro cerrado, 0600), `job.py`, `plan.py` y el comando `dry-run`.

Invariantes que los tests fijan: el pod se destruye por cualquier camino y "destruido" significa que el proveedor dice que ya no existe; si no se puede descargar el resultado, el pod se **conserva** salvo que aceptes perderlo; un LoRA solo cuenta tras `receive_output`; los secretos solo viajan por stdin.

`adapters.py` (`RestRunpodClient`, `OpenSshSessionFactory`) lanza `NotImplementedError` a propósito: hay que escribirlos contra RunPod y SSH reales. Por eso los comandos `run` y `sweep` de la CLI aún no existen.

## Krea 2 en remoto (`[run] model = "krea2"`)

El mismo pipeline sirve a los dos trainers; `[run] model` (`ltx23` por defecto, así los `remote.toml` anteriores siguen siendo LTX) elige cuál. Lo que cambia con `krea2`:

- **Config:** `[training]` se valida con `TrainingConfig` (la de Krea 2 en la UI), no con `LTX23TrainingConfig`. `validate` **falla con claves que el modelo no usa**: las dos clases ignoran claves desconocidas, así que una clave de LTX pegada en un run de Krea 2 (o una errata) se perdería sin aviso y se entrenaría con el valor por defecto. El flag de 12 GB que se exige apagado es `activation_offload`.
- **Repos:** uno solo, `AcademiaSD/Krea-2-NF4-for-LoRA-Training` (~17 GB, no gated). `[huggingface] repos` vacío toma el del modelo; una lista con un número de repos que no es el del modelo se rechaza.
- **Descargas:** pre-caché = todo menos `weights/` (el transformer NF4, 7,1 GB) y `LoRAs/`; entrenamiento = `weights/`. Unos 17 GB frente a los ~107 GB de LTX.
- **Workers:** `precache_worker.py` y `train_worker.py` con el paquete `workers/krea2/`, que ahora viajan en el bundle.
- **Pesos de curación:** el trainer de Krea 2 lee `curation_report.json` (y `curation_overrides.json`) de la carpeta del dataset al entrenar. Viajan **reescritos** a los nombres opacos y solo con los campos que el trainer lee (scores, pesos, umbral, baselines); se descartan las imágenes que no viajan. En el pod, tras el pre-caché se borran las imágenes y captions pero se quedan esos dos archivos, que no tienen píxeles.
- **Plantilla:** `remote init --model krea2` escribe 1280² (el máximo que produce el pre-caché, `max_side` 1280), rank/alpha 64 en `attn+ff`, LR 1e-4 coseno, `adamw8bit_paged`, checkpointing activado y sin offload; 2000 pasos en `--full`. **Sin probar en un pod.**
- **Sin probar:** que el trainer de Krea 2 (`torch.compile` por bloque, checkpointing), validado con torch 2.14, funcione con el torch 2.8 de la imagen; cuánta RAM usa el pre-caché (`min_ram_gb` sigue en 48, pensado para LTX); VRAM y velocidad a 1280² en la 5090. Lo primero, un smoke `--model krea2`.

## Qué ve el pod y qué queda en él

- **Nombres opacos y sin metadatos.** `package_dataset` renombra cada par imagen+caption a `00001.jpg` + `00001.txt` (una subcarpeta pasa a ser `d001/`, así el trainer ve la misma estructura) y quita los metadatos de cada imagen **sin recodificarla**: EXIF (GPS, fecha, número de serie, miniatura), XMP, IPTC, comentarios, mapas de profundidad MPF y cualquier dato pegado tras el final del archivo. Cada formato pasa por una lista blanca de lo que necesita el decodificador. El perfil ICC se conserva. Los workers LTX nunca aplican la orientación EXIF, así que perderla no cambia lo que entrenan. Una imagen que no se puede analizar se **rechaza** en vez de enviarse tal cual. La tabla para volver a los nombres originales se queda en local: `<output.dir>/<run>.names.json` (0600). Ojo: el contenido de los captions viaja tal cual, así que el trigger word no debe ser el nombre real.
- **Cuánto tiempo están las imágenes en el pod.** La clave del run se borra en cuanto el dataset (y el estado de reanudación) está descifrado, junto con los archivos `.age` que solo ella abre (evento `key_wiped`). Las imágenes descifradas se borran en cuanto termina el precache (`dataset_wiped`): el trainer solo lee la caché (`LTX23Dataset.from_cache`). Así, durante la descarga del transformer y el entrenamiento solo queda la caché, que **sigue siendo el dataset**: los latents se decodifican de vuelta a las imágenes con el VAE, y los embeddings salen de los captions. Se necesita hasta el final.
- **Borrado en el pod, dos pasadas.** Al terminar, el entrypoint borra lo que quede de la clave, del dataset descifrado y de la caché. Si el sellado sale bien, borra también `out/` (el LoRA en claro, los checkpoints y los logs), `runs/` e `in/`. Si sale mal, `out/` se conserva porque es la única copia, se emite `plaintext_kept` y el run lo avisa. Después, una vez descargado el resultado, el orquestador lanza `job.cleanup_command` contra `/workspace/{in,out,runs,cache,status.json}`, `/dev/shm/xfti`, el bundle y `sealed/`. `sealed/` solo se conserva si algo sellado no llegó a descargarse. El modelo y el venv se quedan: son descargas públicas y un pod reutilizado no vuelve a bajar 100 GB. La segunda pasada es la que importa en un pod **manual**, que nadie destruye, y porque `/workspace` en RunPod es el disco de volumen, que sobrevive a un *Stop*.
- **Dependencias verificadas.** `pod_runtime/requirements.lock` fija todo salvo torch, con hashes (Linux x86_64, CPython 3.12). `bootstrap.sh` lo instala con `--require-hashes --no-deps`. torch, triton y nvidia-* quedan fuera a propósito (`pod_runtime/torch.overrides`): son los de la imagen o los de `torch_spec`. El comando para regenerarlo está en la cabecera del propio archivo.
- **Lo que esto no cubre.** Mientras entrena, quien tenga root en el host puede leer la RAM y la VRAM, y ahí están el dataset descifrado y el LoRA. El campo `image` de `remote.toml` no se aplica a un pod manual: la imagen es la que elijas en la consola.

## Todavía NO existe

- **Adaptadores reales** de RunPod (endpoints, autenticación, etiquetas, cómo informa host/puerto SSH) y de SSH (fijar la huella del host; RunPod no da una contra la que comparar). Con ellos, los comandos `run` y `sweep`.
- **Vigilante como proceso aparte**: hoy es un hilo del propio `run`; si matas el orquestador entero, solo `sweep` limpia.
- **Borrado del text encoder tras el precache** y **sellado selectivo de checkpoints** (opciones de disco/descarga, ver abajo).

## Valores por defecto de `init`

Sin `--advanced`: nombre `run-AAAAMMDD-HHMM` (único), modo `smoke` (con `stop_after = "precache"` y disco de 100 GB; con `--full`, 200 GB y entrenamiento completo), imagen `runpod/pytorch:3.1.0-cu1281-torch280-ubuntu2404`, **8 h** y tope de **$0,50/h** en smoke (**$1,50/h** en full, provisionales), variables `RUNPOD_API_KEY` y `HF_TOKEN`, clave `age` en `~/.age/key.txt` (se crea si falta) y la primera clave SSH que exista de `~/.ssh/id_ed25519`, `~/.ssh/id_runpod`. Las carpetas y claves usadas se guardan, como rutas y nunca secretos, en `~/.xfti/defaults.toml` (fuera del repositorio). Las constantes están al inicio de `application/remote_init.py`. Ojo: con 8 h y 2 intentos, el techo de coste es precio × 8 × 2; `dry-run` lo muestra.

## Pod manual: `run --pod HOST:PUERTO`

Por ahora **el pod lo creas y lo destruyes tú** en la consola de RunPod (eliges la GPU según lo que haya). `run` solo se conecta por SSH: sube el código y el dataset cifrado, manda los secretos por stdin, ejecuta, y baja y descifra el resultado. No hay adaptador de RunPod que cree pods (`RestRunpodClient` lanza un error a propósito) y `ManualPodClient.terminate_pod` se niega a destruir: ni el vigilante ni los reintentos tocan un pod ajeno, así que hay **un solo intento** y el pod **sigue facturando hasta que lo destruyas**. No se pide `RUNPOD_API_KEY`. SSH: `ssh-keygen` no se usa para nada más; clave con `IdentitiesOnly`, `BatchMode` (sin avisos interactivos: si la clave tiene frase, `ssh-add` antes), huella del servidor fijada en un `known_hosts` desechable por ejecución (confianza en el primer uso, la API no da huella para comparar) y los archivos viajan como `cat` por la misma conexión. Los LoRAs se bajan **a medida que se generan** (`[output] stream_checkpoints`, activo por defecto): el pod sella cada `.safetensors` terminado a tu clave pública (`ckpt-NNNN.age`, sin el nombre del trainer) y avisa con un evento; aquí un hilo lo descarga por otra conexión SSH y lo pasa por `receive_output`. Llegan a `<output.dir>/<run>.checkpoints/NNNN/`, aparte de la carpeta final, que sigue siendo el resultado autoritativo y vuelve a incluirlos. Un archivo cuenta como terminado solo si su cabecera safetensors cuadra con su tamaño y no cambió entre dos lecturas (el trainer lo escribe en el sitio). Un fallo con un intermedio es una nota, nunca tumba el run.

**Continuar un LoRA en otro pod.** Al terminar, el pod sella aparte (`resume.age`, `[output] keep_resume_state`, activo por defecto) lo que el trainer necesita para seguir: `resume_checkpoint/` (adaptador), `optimizer.pt` y `current_step.txt`. Llega a `<output.dir>/<run>.resume/`. Para continuar, en un `remote.toml` con otro nombre de run: `[run] resume_from = "<esa carpeta>"` y un `[training] total_steps` mayor que el paso guardado. La carpeta viaja cifrada con la clave del run, el pod comprueba su digest antes de las descargas grandes y la deja en la carpeta de salida (que `_clear_previous_run` ya vació) para que el trainer la restaure como hace en local. `validate` falla si falta algún archivo, si `total_steps` no supera el paso guardado, si las capas del adaptador guardado no coinciden con `lora_only_attn` (para continuar un LoRA de solo atención hay que poner `true`; un run nuevo de LTX siempre entrena también FF), o si el `lora_rank` difiere: en ese caso el trainer descartaría el estado **en silencio** y empezaría en el paso 0. Lo que no se recupera: la posición del sampler (el orden de las muestras se reinicia con la misma semilla), y el LR coseno se recalcula con el nuevo `total_steps`, así que en el punto de reanudación es más alto que donde terminó el run anterior. Los logs del primer tramo se quedan en su carpeta; el segundo run escribe los suyos desde cero. Un fallo al bajar el estado de reanudación es una nota: el LoRA ya está a salvo, pero ese run no se podrá continuar.

## Dónde viven los tokens (HF y RunPod)

Nunca en `remote.toml` (ahí solo va el **nombre** de la variable) ni en el repositorio. Para no teclearlos en cada corrida: `~/.xfti/secrets.toml`, en una carpeta 0700 y con el archivo 0600 (`infrastructure/remote_secrets.py`). Orden de búsqueda: **variable de entorno** (sobrescribe) → **archivo** → **preguntar** en la terminal, sin mostrarlo, y ofrecer guardarlo. Un archivo legible por otros usuarios se **rechaza** (con la orden `chmod 600`) en vez de confiar en él o arreglarlo en silencio. Ningún mensaje, log ni registro de auditoría contiene el valor. Comandos: `secrets set NAME`, `secrets list` (solo nombres), `secrets forget NAME`. Es texto plano en tu disco: protege de verlo en el historial o en el repo, no de un programa malicioso que ya corra como tú, así que el token de Hugging Face debe ser de **solo lectura**.

## Modo smoke: parar tras el precache

`[run] mode = "smoke"` + `stop_after = "precache"` valida red, entorno y cifrado sin bajar el transformer ni entrenar: la descarga pasa de ~107 GB a **~64 GB** (base sin transformer: 63,3 GB, medido). El pod sella solo los logs (sin LoRA), borra todo y termina con código 0.

- Disco mínimo: **90 GB** con `stop_after = "precache"`, **150 GB** en cualquier run que entrene (`MIN_PRECACHE_DISK_GB` / `MIN_CONTAINER_DISK_GB` en `domain/remote_config.py`).
- Un run con `mode = "full"` **no puede** parar antes: datos reales siempre se procesan hasta el final.
- El sondeo de red cuenta solo lo que ese run va a descargar.

## Cómo se arranca un pod (lo que hará el orquestador)

1. `build_bundle()` → tar + SHA-256; se sube por SSH y se **comprueba el hash en el pod antes de extraer** a `/opt/xfti`.
2. `bash /opt/xfti/pod_runtime/bootstrap.sh` (primero `ensure_age.sh`), con las variables que toque probar:
   `XFTI_TORCH_SPEC`, `XFTI_TORCH_INDEX` (vacías = usar el torch de la imagen), `XFTI_VENV`, `XFTI_REQUIREMENTS`.
3. `XFTI_WORKER_PYTHON=/workspace/venv/bin/python PYTHONPATH=/opt/xfti/src python -m feature_pipeline.pod.entrypoint`, con el envelope por stdin.
   Claves opcionales del job: `stop_after`, `check_env`, `min_free_disk_gb`, `min_download_mbps`, `max_download_fraction`.

Códigos de salida del entrypoint: 0 ok, 1 fallo, 2 entrada inválida, 3 plazo agotado, **4 red lenta, 5 entorno inservible** (4 y 5 se deciden antes de la descarga grande: destruir y reintentar en otro host).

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

## Primer pod de prueba (2026-12-18, a mano, sin orquestador)

RTX **A4000** (Ampere `sm_86`, 16 GB), imagen `runpod/pytorch:3.1.0-cu1281-torch280-ubuntu2404`, 100 GB de disco de contenedor, sin volumen, solo SSH, $0,26/h. Datos: ninguno sensible. El tipo de nube (Secure/Community) y spot **no se comprobaron**: no importaba para esta prueba y no vale para una con datos reales.

**Medido:**

| Qué | Resultado |
|---|---|
| Driver / CUDA del host | 595.112.07 / 13.2 (la imagen CUDA 12.8 funciona encima) |
| torch / torchvision | `2.8.0+cu128` / `0.23.0+cu128`; `torch.cuda.is_available()` true |
| Arquitecturas del torch de la imagen | `sm_70 75 80 86 90 100 120`: **incluye Blackwell**, no hace falta otro torch para la 5090 |
| Python | 3.12.3 |
| Disco `/` | overlay de 100 GB con 16 MB usados: **la imagen no cuenta** dentro del disco de contenedor |
| `/dev/shm` | 17-18 GB libres |
| RAM del contenedor | **34,5 GB** (cgroup); `/proc/meminfo` decía 376,5 GB (RAM del servidor) |
| Código desde GitHub | `git clone --depth 1` correcto; el hash coincidió con el commit empujado; `import feature_pipeline.pod.entrypoint` sin instalar nada |
| `bootstrap.sh` | **51 s**; `bootstrap: imports ok` con las versiones fijadas de `requirements.txt` sobre el torch 2.8 de la imagen |
| Informe de entorno | sin problemas; `bnb_nf4: ok` (kernel NF4 de `bitsandbytes` 0.49.2 funcionando en la GPU) |
| `age` | no viene en la imagen; `apt-get install age` → 1.1.1 (Ubuntu 24.04); cifrado/descifrado con nuestro código OK, y una clave distinta **no** descifra |
| Red hacia Hugging Face (una conexión, 8 archivos de 34,65 MB) | 17,1 s para 277 MB: **~130 Mbps de media** (74-175 Mbps según archivo). Descargar ~107 GB así: ~1,8 h |

**Hallazgo con el Mac (age 1.4.0):** `age-keygen` genera por defecto claves **post-cuánticas** (`age1pq1…`) y el `age` del pod (1.1.1, Ubuntu 24.04) no las entiende: ni para descifrar el dataset ni para sellar el LoRA a tu clave. Todas las claves se piden ahora clásicas con `age-keygen -pq=false` (las versiones anteriores a 1.4 no conocen la opción y se reintenta sin ella), una clave pública `age1pq1…` se rechaza con un mensaje que dice qué hacer, y la clave efímera post-cuántica se rechaza. Pasar a post-cuántico exigiría un `age` ≥ 1.3 en el pod (binario oficial con hash fijado).

**Consecuencias:**
- `min_download_mbps = 200` **habría rechazado este pod**. Fue un supuesto mío; hay que bajarlo y medir con varias conexiones en paralelo (falta).
- El informe de entorno leía la RAM de `/proc/meminfo` y habría aprobado un pod con 34 GB para un trabajo que necesita ~48. **Corregido**: toma el menor entre la RAM del servidor y el límite del cgroup (v1 y v2), con tests (`pod/env_report.available_ram_gb`).
- Los pesos NF4 están partidos en **miles de archivos pequeños** (el mayor, ~35 MB; la mayoría 2-9 MB): la latencia por petición puede pesar tanto como el ancho de banda. Sin medir.

**No probado todavía:** el orquestador contra RunPod, el entrypoint completo en el pod, la descarga del modelo, el precache (y cuánta RAM usa con ~34 GB) y el entrenamiento. Tampoco Blackwell: esta GPU no lo es.

## Escalera de pruebas (cambiar una sola variable cada vez)

1. **GPU Ada** (p. ej. RTX 4090, misma arquitectura que la 4070 Ti), **el mismo venv exacto** (`torch 2.14.1+cu126`), ajustes de 12 GB activos, `smoke`, datos sintéticos. Valida la tubería entera sin incógnitas de cómputo.
2. **RTX 5090**, mismas versiones pero `torch`/`torchvision` en build **cu128**, mismos ajustes. Valida solo Blackwell.
3. **RTX 5090**, `low_vram_12gb=false` y `activation_offload=false`. Mide velocidad y VRAM.
4. **Run completo** con datos reales, solo tras pasar 1-3.

Las ruedas de PyTorch traen su propio CUDA: la versión de CUDA de la imagen base importa poco mientras el driver del host la soporte.

## Hallazgos de la última sesión (medidos en esta máquina)

- El informe de entorno se probó con el venv local y la 4070 Ti: `torch 2.14.1+cu126`, arquitecturas `sm_50…sm_90`, GPU `sm_89`, NF4 de `bitsandbytes` OK, 61,9 GB de RAM. Mostró un fallo de mi primera regla: una Ada (`sm_89`) usa los kernels `sm_86`; la regla correcta es *mismo major y minor ≤ GPU*, o PTX. **El mismo venv no sirve para la 5090**: `sm_120` necesita su propio cubin (major 12) y el build cu126 llega a `sm_90`.
- `scripts/setup_training_runtime.sh` apunta por defecto a **cu128 con `torch>=2.9,<2.11`**; el venv actual acabó en **2.14.1+cu126**, que es su rama de reserva (cu126, `torch>=2.7.1`). Es decir, el intento cu128 no prosperó aquí por una razón que no sé. Conviene averiguarla antes del paso 2 de la escalera.
- Los workers LTX 2.3 **no importan `sageattention`** (el script de setup lo instala, pero no lo usan). Importan torch, torchvision, diffusers, transformers, accelerate, peft, bitsandbytes, safetensors, numpy, pillow y huggingface_hub.
- `workers/` contiene archivos `._*.py` de macOS (no son Python; no están en git). El bundle los excluye.
- El trainer carga el transformer bf16 (38 GB) **en RAM** antes de reemplazarlo por el NF4: el informe avisa si el pod tiene menos de 48 GB de RAM.

## Abierto: se decide con las pruebas

| Duda | Cómo se decide |
|---|---|
| Imagen base: `runpod/pytorch:3.1.0-cu1320-torch280-ubuntu2404` y variantes (CUDA 12.8.1 / 12.9.0 / 13.1.0 / 13.2.0). Preferencia: **12.8.1** (mínimo para Blackwell; más hosts; menos riesgo con `bitsandbytes`) | Paso 2 |
| `torch 2.8.0` de la imagen **frente a `2.14.1`** del venv (¿funcionan los workers con la 2.8?) | Imports, NF4 y arquitecturas OK con 2.8.0+cu128; faltan los workers reales (precache) |
| ¿Existe `torch 2.14.1` para CUDA 12.8? | Mirar el índice de PyTorch al llegar al paso 2 |
| `bitsandbytes 0.49.2` en `sm_120` (en `sm_86` funciona) y `sageattention` (no se usa) | Paso 2 |
| ~~Python 3.12 (Ubuntu 24.04) frente a 3.13 del venv~~ | **Resuelto**: 3.12.3 instala y pasa el informe |
| Velocidad real de descarga de RunPod | Medido **~130 Mbps** con una conexión en un pod A4000; falta en paralelo y en la 5090. Ajustar `min_download_mbps` (200: **demasiado alto**) y `max_download_fraction` (0,4, sin base empírica) |
| Disponibilidad y precio de GPU (4090/5090) en Secure Cloud | Consola de RunPod |
| ~~¿Cuenta la imagen dentro del disco de contenedor?~~ | **No** (overlay de 100 GB con 16 MB usados) |
| ~~Tamaño de `/dev/shm` del pod~~ | **17-18 GB** en el A4000; comprobar en cada host |
| ¿Permite RunPod una API key acotada a un pod? | Documentación / consola |
| Repo privado de HF: **ya no hace falta** (el NF4 está en HF); queda confirmar acceso con tu token | `validate` |
| RAM del pod de la 5090 (el trainer necesita ~48 GB; el A4000 tenía 34,5 GB) | Informe de entorno; en un run que entrena, `[runpod] min_ram_gb` (48) **rechaza el pod antes de la descarga** (salida 5). Con `stop_after = "precache"` no se exige |
| Partes del dataset que no deben salir de tu máquina | Decisión tuya; `dataset.exclude` lo soporta |

## Dónde ajustar cada cosa

| Quiero cambiar… | Tocar |
|---|---|
| Imagen base, precio, tope de horas, disco, umbrales de red | `[runpod]` en `remote.toml` |
| Repos de HF | `[huggingface] repos` |
| Qué trainer usa el run | `[run] model` (`ltx23` o `krea2`) |
| Hiperparámetros y los flags de 12 GB | `[training]` (se valida con `LTX23TrainingConfig` o, con `model = "krea2"`, `TrainingConfig`) |
| Qué se descarga en cada etapa | `pod/model_plan.py` (una función por etapa y modelo) |
| Qué torch se instala, versión de dependencias | Variables de `bootstrap.sh` y `pod_runtime/requirements.txt` |
| Qué código viaja al pod | `BUNDLE_SPEC` en `remote_code_bundle.py` (un test avisa si falta un import) |
| Qué condiciones del entorno detienen el job | `pod/env_report.evaluate` |
| Qué sale de tu máquina | `remote_package.list_dataset_files` y `[dataset] exclude` |
| Qué vuelve del pod | `remote_output.select_output_files` (`RESULT_SUFFIXES`, `LOG_SUFFIXES`) |
| RAM mínima para entrenar | `[runpod] min_ram_gb` |
| Qué hace un fallo con el resultado parcial | `[safety] download_on_failure` (si es `false`, no se descarga y se pierde con el pod) |
| Parar tras el precache (run de validación) | `[run] stop_after` (solo con `mode = "smoke"`) |
| Cómo se instala `age` en el pod | `pod_runtime/ensure_age.sh` |
| Plazo y tiempo de gracia del entrenador | `[runpod] max_runtime_hours`; `INTERRUPT_GRACE_SECONDS` en `pod/entrypoint.py` |

## Límites que siguen vigentes

- RunPod no ofrece cómputo confidencial: mientras entrena, los datos están descifrados en la memoria y el disco del host. Secure Cloud reduce el riesgo, no lo elimina.
- Esto **reduce** la exposición; no la garantiza.
- El orquestador no se ha ejecutado contra RunPod. El pod de prueba (arriba) validó a mano el código, el bootstrap, el informe de entorno, `age` y la red; el resto (descarga del modelo, precache, entrenamiento) solo está probado con sustitutos. El test con `age` real se omite si no está instalado.
- `remote.toml` lleva rutas tuyas (no secretos). Está en `.gitignore`.
