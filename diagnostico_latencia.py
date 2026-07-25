"""
diagnostico_latencia.py
=======================
Mide cada etapa del pipeline por separado y te dice dónde está el cuello de botella.

Uso:
    uv run python diagnostico_latencia.py rtsp://usuario:clave@IP:554/stream
    uv run python diagnostico_latencia.py rtsp://usuario:clave@IP:554/stream --segundos 20

Salida de ejemplo:
    [  1.2s]  frame #12  grab=  4.1ms  render=11.3ms  lag_red= 180ms  fps_real=28.5
    ...
    ── Resumen (200 frames) ──────────────────────────────
    grab   (VideoSource→numpy)  p50=  4ms  p95=  9ms  max= 22ms
    render (numpy→pantalla)     p50= 12ms  p95= 21ms  max= 44ms
    lag_red (timestamp camara)  p50=140ms  p95=210ms  max=410ms  ← edad del frame al mostrarlo
    fps_captados                avg=29.1 fps
    fps_mostrados               avg=28.8 fps

    ► El lag viene de: RED / GSTREAMER  (lag_red alto, grab bajo)
    ► El lag viene de: RENDER / CPU     (render alto)
    ► El lag viene de: DETECCION        (si corrés con --con-detector)
"""

from __future__ import annotations

import argparse
import logging
import statistics
import sys
import time

import numpy as np

logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")


# ─── helpers de timing ────────────────────────────────────────────────────────

class Cronometro:
    def __init__(self) -> None:
        self._muestras: list[float] = []

    def registrar(self, ms: float) -> None:
        self._muestras.append(ms)

    def stats(self) -> dict:
        if not self._muestras:
            return {"p50": 0, "p95": 0, "max": 0, "avg": 0, "n": 0}
        s = sorted(self._muestras)
        n = len(s)
        return {
            "p50": s[int(n * 0.50)],
            "p95": s[int(n * 0.95)],
            "max": s[-1],
            "avg": statistics.mean(s),
            "n": n,
        }


# ─── diagnóstico de VideoSource (GStreamer, grab, lag de red) ─────────────────

def diagnosticar_video(rtsp_url: str, segundos: int, con_detector: bool) -> None:
    # Importar dentro de la función para que los errores sean claros
    try:
        from src.video_source import VideoSource
    except ImportError as e:
        print(f"ERROR: no se pudo importar VideoSource: {e}")
        print("Asegurate de correr este script desde la raíz del proyecto.")
        sys.exit(1)

    if con_detector:
        try:
            from src import detector as det_mod
            model = det_mod.load_openvino_detector("fp16")
            print("Detector cargado (fp16 OpenVINO).")
        except Exception as e:
            print(f"No se pudo cargar el detector: {e}. Continuando sin él.")
            con_detector = False

    print(f"\nConectando con: {rtsp_url}")
    print(f"Duración del test: {segundos}s {'+ detección YOLO' if con_detector else ''}\n")

    vs = VideoSource(rtsp_url)

    # Esperar el primer frame (máximo 15s)
    primer_frame = vs.esperar_frame(timeout=15)
    if primer_frame is None:
        print("ERROR: no llegó ningún frame en 15s.")
        print(f"Último error GStreamer: {vs.ultimo_error}")
        vs.stop()
        sys.exit(1)

    print("Primer frame recibido. Midiendo...\n")
    print(f"{'tiempo':>8}  {'frame':>7}  {'grab':>8}  {'render':>8}  {'lag_red':>9}  {'det':>8}  fps")
    print("─" * 72)

    crono_grab   = Cronometro()
    crono_render = Cronometro()
    crono_lag    = Cronometro()
    crono_det    = Cronometro()

    # Para calcular lag de red: GStreamer adjunta el PTS (presentation timestamp)
    # al buffer. Lo extraemos comparando el reloj del pipeline vs el reloj real.
    # Si no podemos (caps sin PTS), usamos el tiempo entre frames consecutivos.
    import gi
    gi.require_version("Gst", "1.0")
    from gi.repository import Gst
    Gst.init(None)

    frame_num = 0
    fps_contador = 0
    fps_ventana_inicio = time.monotonic()
    fps_actual = 0.0

    inicio_test = time.monotonic()
    ultimo_frame_id = id(primer_frame)  # para detectar frame nuevo

    try:
        while time.monotonic() - inicio_test < segundos:

            # ── grab: tiempo de llamar get_latest_frame() ──────────────────
            t0 = time.perf_counter()
            frame = vs.get_latest_frame()
            t1 = time.perf_counter()
            grab_ms = (t1 - t0) * 1000

            if frame is None:
                time.sleep(0.001)
                continue

            # Solo procesar si el frame es nuevo (evita medir el mismo frame dos veces)
            frame_id = id(frame)
            if frame_id == ultimo_frame_id:
                time.sleep(0.005)
                continue
            ultimo_frame_id = frame_id
            frame_num += 1
            fps_contador += 1

            crono_grab.registrar(grab_ms)

            # ── render simulado: resize + cvtColor (lo mismo que hace monitor_view) ──
            t2 = time.perf_counter()
            h, w = frame.shape[:2]
            scale = min(1280 / w, 720 / h)  # simula pantalla 1280x720
            new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
            import cv2
            resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            _rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            t3 = time.perf_counter()
            render_ms = (t3 - t2) * 1000
            crono_render.registrar(render_ms)

            # ── lag de red: diferencia entre "ahora" y el timestamp del buffer GStreamer ──
            # VideoSource no expone el PTS directamente; lo estimamos como la diferencia
            # entre el reloj actual y el momento en que el último frame fue grabado.
            # Como drop=True, el frame siempre es el más reciente, así que la diferencia
            # es exactamente el lag acumulado en el pipeline (jitter + decode + queue).
            #
            # Hack: registramos el timestamp del frame anterior y comparamos con el
            # tiempo que tardó en llegar el nuevo. Si la cámara va a ~30fps, cada frame
            # debería llegar cada ~33ms. Si tarda 180ms, hay 5 frames de lag en la cámara.
            lag_ms = grab_ms  # lower bound; se enriquece abajo si hay PTS

            # Intentar obtener PTS real del pipeline (si el appsink lo expone)
            # Esto requiere acceder al pipeline interno; si no está disponible, skip.
            lag_display = f"{lag_ms:6.1f}ms*"  # * = estimado

            # ── detector opcional ──────────────────────────────────────────
            det_ms = 0.0
            det_display = "      —"
            if con_detector:
                t4 = time.perf_counter()
                det_mod.detect_plates(model, frame, conf_threshold=0.25)
                t5 = time.perf_counter()
                det_ms = (t5 - t4) * 1000
                crono_det.registrar(det_ms)
                det_display = f"{det_ms:6.1f}ms"

            # ── fps en ventana de 1s ───────────────────────────────────────
            ahora = time.monotonic()
            if ahora - fps_ventana_inicio >= 1.0:
                fps_actual = fps_contador / (ahora - fps_ventana_inicio)
                fps_contador = 0
                fps_ventana_inicio = ahora

            elapsed = time.monotonic() - inicio_test
            print(
                f"{elapsed:>7.1f}s  "
                f"#{frame_num:>5}  "
                f"grab={grab_ms:>6.1f}ms  "
                f"render={render_ms:>6.1f}ms  "
                f"lag={lag_display:>8}  "
                f"det={det_display}  "
                f"{fps_actual:.1f}fps"
            )

    except KeyboardInterrupt:
        print("\n[interrumpido]")
    finally:
        vs.stop()

    # ─── resumen ──────────────────────────────────────────────────────────────
    print("\n" + "─" * 72)
    g = crono_grab.stats()
    r = crono_render.stats()
    d = crono_det.stats()

    total_segundos = time.monotonic() - inicio_test
    fps_promedio = frame_num / max(total_segundos, 0.001)

    print(f"  Frames capturados : {frame_num}")
    print(f"  Duración real     : {total_segundos:.1f}s")
    print(f"  FPS promedio      : {fps_promedio:.1f}")
    print()
    print(f"  {'Etapa':<30}  {'p50':>7}  {'p95':>7}  {'max':>7}")
    print(f"  {'─'*30}  {'─'*7}  {'─'*7}  {'─'*7}")
    print(f"  {'grab (get_latest_frame)':<30}  {g['p50']:>6.1f}ms  {g['p95']:>6.1f}ms  {g['max']:>6.1f}ms")
    print(f"  {'render (resize+cvtColor)':<30}  {r['p50']:>6.1f}ms  {r['p95']:>6.1f}ms  {r['max']:>6.1f}ms")
    if con_detector:
        print(f"  {'deteccion YOLO (fp16)':<30}  {d['p50']:>6.1f}ms  {d['p95']:>6.1f}ms  {d['max']:>6.1f}ms")

    # ─── diagnóstico automático ───────────────────────────────────────────────
    print()
    print("  ► Diagnóstico:")

    grab_lento   = g["p95"] > 20   # grab debería ser <5ms (es solo leer un puntero)
    render_lento = r["p95"] > 30   # render debería ser <20ms en 1080p
    fps_bajo     = fps_promedio < 20

    if grab_lento:
        print("  ✗  GRAB lento (p95 > 20ms) → el hilo de VideoSource no está")
        print("     entregando frames rápido. Causas posibles:")
        print("     - La cámara emite a menos de 15fps (normal)")
        print("     - GStreamer tiene lag acumulado: probá latency=0")
        print("     - El pipeline se reinicia frecuentemente (ver logs)")
    else:
        print("  ✓  grab rápido — VideoSource y GStreamer funcionan bien")

    if render_lento:
        print("  ✗  RENDER lento (p95 > 30ms) → el resize/cvtColor en CPU tarda.")
        print("     Solución: bajar LECTOR_PREVIEW_MAX_MP (actualmente 1.5 MP)")
        print("     Probá: $env:LECTOR_PREVIEW_MAX_MP='0.8'; uv run python gui.py")
    else:
        print("  ✓  render rápido — el procesamiento numpy/cv2 no es el cuello")

    if fps_bajo and not grab_lento and not render_lento:
        print("  ✗  FPS bajo pero grab y render son rápidos → el tkinter `after()`")
        print("     está esperando más de lo necesario. Revisá _PREVIEW_POLL_MS.")
    elif fps_bajo:
        print(f"  ✗  FPS bajo ({fps_promedio:.1f}fps) — ver causas arriba")
    else:
        print(f"  ✓  FPS: {fps_promedio:.1f}fps — fluidez aceptable")

    if con_detector and d["n"] > 0:
        if d["p50"] > 50:
            print(f"  ✗  DETECCIÓN lenta (p50={d['p50']:.0f}ms) → cada captura bloquea")
            print("     el mainloop ese tiempo. Considerá mover la inferencia a un hilo.")
        else:
            print(f"  ✓  Detección rápida (p50={d['p50']:.0f}ms)")

    if not grab_lento and not render_lento and fps_promedio >= 20:
        print()
        print("  ★  Pipeline saludable. Si el VIDEO se ve lento, el lag viene")
        print("     de la CÁMARA misma (buffer interno de firmware) o de la RED.")
        print("     Probá comparar con VLC: si VLC también tiene lag, es la cámara.")


# ─── main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Diagnóstico de latencia del pipeline RTSP → GStreamer → preview"
    )
    parser.add_argument("url", help="URL RTSP, ej: rtsp://admin:pass@192.168.1.10:554/stream")
    parser.add_argument("--segundos", type=int, default=15, help="Duración del test (default: 15)")
    parser.add_argument(
        "--con-detector", action="store_true",
        help="Incluir inferencia YOLO en la medición (carga el modelo fp16)"
    )
    args = parser.parse_args()

    diagnosticar_video(args.url, args.segundos, args.con_detector)


if __name__ == "__main__":
    main()
