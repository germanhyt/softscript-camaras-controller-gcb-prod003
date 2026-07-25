# Lector de Placas v3 (PoC ALPR)

PoC de reconocimiento automático de placas vehiculares (ALPR) sobre CPU Intel:

- **Detección**: YOLO (`ultralytics`) con el modelo entrenado en `modelos/pytorch/best.pt`.
- **OCR**: [`fast-plate-ocr`](https://github.com/ankandrew/fast-plate-ocr) con el modelo `cct-xs-v2-global-model`, forzando **OpenVINO** (`OpenVINOExecutionProvider`) como backend de ONNX Runtime.

## Instalación

```bash
uv sync
```

Esto instala `ultralytics`, `fast-plate-ocr[onnx-openvino]` y `opencv-python-headless`, con `torch`/`torchvision` en su variante CPU (sin CUDA).

## Ejecución

```bash
# Con una imagen propia
uv run python main.py --image ruta/a/tu/foto.jpg

# Sin argumentos: descarga y usa una imagen de muestra la primera vez
uv run python main.py
```

El modelo OCR se descarga automáticamente la primera vez a `modelos/fast-ocr/cct-xs-v2-global-model/`. La imagen anotada se guarda en `output/output.jpg`.

## Interfaz gráfica

```bash
uv run python gui.py
```

La ventana arranca **maximizada** y **F11** alterna a pantalla completa sin bordes (**Escape** vuelve). Tiene dos pestañas: **Monitor** y **Cámaras**.

El tamaño de todo (texto, botones, paneles) se deduce del DPI real del monitor, así que se ve igual de grande en una pantalla normal que en una HiDPI. Dos variables de entorno lo ajustan:

```bash
LECTOR_ESCALA_UI=2.4 uv run python gui.py    # 20% más grande que el automático
LECTOR_PREVIEW_MAX_MP=0 uv run python gui.py # el video llena el visor entero
```

`LECTOR_PREVIEW_MAX_MP` limita cuántos megapíxeles se dibujan en el visor y con eso cambia tamaño por fluidez: dibujar cuesta ~18 ms por megapíxel, así que a pantalla completa en un monitor 3K el valor por defecto (1,5) da ~20 fps con el video llenando la altura, `0` lo estira al visor completo a ~14 fps, y `1.2` sube a ~25 fps.

En **Monitor** se elige la variante del detector (`fp16`/`fp32`/`int8`, exports OpenVINO en `modelos/openvino/`), el modelo OCR (`cct-xs-v2-global-model`/`cct-s-v2-global-model`), se carga una foto o un video (se reproduce en loop) y se dispara la detección+OCR con el botón **Capturar** o la tecla **espacio** — solo se llama al OCR si YOLO detectó una placa. Cada captura exitosa se guarda en `output/capture_<fecha_hora>.jpg`.

## Administración de cámaras IP

La pestaña **Cámaras** registra cámaras RTSP y las abre en el visor.

- **Agregar**: nombre, ubicación y URL RTSP completa (`rtsp://usuario:clave@192.168.1.64:554/Streaming/Channels/101`). Antes de guardarla, el sistema se conecta por GStreamer y espera imágenes hasta 8 segundos: **si no llegan frames, la cámara no se guarda** y se explica el motivo. La contraseña se muestra siempre enmascarada.
- **Ver**: un clic en la tarjeta abre esa cámara en el visor y vuelve a Monitor. La cámara anterior se cierra, así que solo hay una conexión RTSP viva por vez. La detección y el OCR funcionan igual que con un archivo.
- **Probar conexión**: revalida una cámara ya registrada. El estado (`Conectada` / `Sin conexión` / `Sin verificar`) es siempre el de la última prueba —no se sondea en segundo plano— y por eso no se guarda en disco.
- **Editar**, **Deshabilitar** (una cámara deshabilitada no se conecta) y **Eliminar** (con confirmación en la propia tarjeta).

Las cámaras se guardan en `data/cameras.json`, que está en `.gitignore` porque contiene credenciales.

## Integración con el parking (contrato ALPR v1)

La capa HTTP vive en `src/integration/` y se configura **solo por JSON** (no `.env`).
Modo **one-shot**: al tomar una orden del parking se dispara una captura automática
(frame completo, sin ROI). Referencia del agente anterior integrado:
`C:\Users\gcbso\Documents\estacionamiento\CAMARAS\softscript-camaras-controller-gcb-prod002`.

```bash
# En la máquina edge (donde corre el agente):
copy config.example.json data\config.json
# Editar data\config.json: parking_api_base_url + parking_api_token
# Ajustar ocr_min_confidence (default 0.35) según pruebas en sede
pip install aiohttp
```

- `data/config.json` — URL base (`…/api/v1`), token Passport, umbrales one-shot
- `data/cameras.json` — cada cámara lleva `id_sede`, `id_puerta`, `tipo_camara`, `codigo_lugar`
- Contrato: repo parking `docs/contrato-alpr-v1.md`

### Producción headless (sin GUI)

```bash
python agent_main.py --log-file logs/agent.log
# o en Windows:
scripts\run_agent_headless.bat
```

El runner (`src/agent/runner.py`) carga modelos, abre cámaras habilitadas, arranca pollers y dispara one-shot al tomar una orden. La GUI sigue siendo solo para operación/prueba.

Arquitectura (Mermaid): [`docs/ARQUITECTURA_ONESHOT.md`](docs/ARQUITECTURA_ONESHOT.md).

Tests:

```bash
set PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python -m pytest tests/ -v -p asyncio
```

El transporte no se fuerza: se prueba UDP y se cae a TCP solo, igual que VLC. Las credenciales viajan como usuario y contraseña del cliente RTSP, no dentro de la URL, así que una contraseña con `@`, `:` o espacios no rompe nada.

### Cuando una cámara no conecta

```bash
uv run python -m src.camera_probe 'rtsp://usuario:clave@192.168.1.64:554/stream'
```

Informa etapa por etapa dónde se corta:

```
URL        rtsp://usuario:clave@192.168.1.64:554/stream
Servidor   192.168.1.64:554   usuario: usuario
Puerto     ✓  acepta conexiones
Stream     ✓  Conectada · 1920×1080 en 0,4 s
```

Si falla en **Puerto**, el problema es de red o de que ahí no hay ningún servidor —no de credenciales ni de códec—: la app lo dice con esas palabras en vez de mandarte a revisar la URL. Con emisores de teléfono, el servidor sólo existe mientras la app está en primer plano y el puerto suele cambiar en cada arranque.

```bash
uv run python -m src.camera_repository    # autocomprobación de la persistencia
```

## Verificar que OpenVINO esta activo

```bash
uv run python -c "import onnxruntime as ort; print(ort.get_available_providers())"
```

Debe aparecer `OpenVINOExecutionProvider`. Si no aparece, reinstala con:

```bash
uv add "fast-plate-ocr[onnx-openvino]"
```

## Estructura

```
main.py                    # CLI: orquesta detección + OCR + reporte + anotación
gui.py                     # Armazón de la GUI: ventana, pestañas y cableado de dependencias

src/detector.py            # Carga YOLO y detecta placas
src/ocr.py                 # Verifica OpenVINO, descarga/carga el modelo OCR, ejecuta reconocimiento
src/utils.py               # Imagen de muestra y dibujo de anotaciones
src/video_source.py        # Captura por GStreamer (rtsp/archivo/webcam), un hilo por fuente
src/camera.py              # Modelo Camera + validación y enmascarado de URLs
src/camera_repository.py   # Único acceso a data/cameras.json (escritura atómica)
src/camera_probe.py        # Valida una cámara: se conecta y exige frames reales
src/camera_manager.py      # Ciclo de vida de los VideoSource de cámaras

ui/theme.py                # Tokens de diseño y estilos ttk
ui/monitor_view.py         # Pestaña Monitor (visor + detección + OCR)
ui/cameras_view.py         # Pestaña Cámaras (alta/edición/baja/prueba)
ui/camera_card.py          # Tarjeta de una cámara

data/                      # cameras.json (ignorado por git: tiene credenciales)
modelos/                   # Pesos del detector (pytorch/, openvino/) y del OCR (fast-ocr/)
output/                    # Imágenes anotadas generadas
assets/                    # Imagen de muestra descargada automáticamente
```

La interfaz nunca toca GStreamer ni el JSON: pide cámaras al repositorio y streams al
manager. Ese corte es lo que permite pasar de una cámara a un mosaico de 12-20 sin
rediseñar nada (`CameraManager.abrir()` admite varias a la vez; hoy el visor usa
`abrir_exclusiva()` porque muestra una).
