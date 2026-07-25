"""Tokens de diseño y estilos ttk compartidos por todas las vistas.

Unico lugar donde viven los colores y las fuentes: las vistas los importan de aca,
nunca se los pasan entre si. Tema oscuro tipo panel de instrumento.
"""

from __future__ import annotations

import logging
import os
import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

logger = logging.getLogger(__name__)

# Tokens de diseño (tema oscuro tipo panel de instrumento)
BG = "#14181C"
PANEL = "#1E242A"
PANEL_ALT = "#232B32"  # segunda capa: tarjetas sobre PANEL
BORDER = "#2E363D"
TEXT = "#E8EAED"
TEXT_MUTED = "#8A9199"
ACCENT_AMBER = "#F2B33D"
ACCENT_GREEN = "#3DDCB4"
ACCENT_ERROR = "#EF6A6F"  # 5.19:1 sobre PANEL (#E5484D original solo llegaba a 4.00:1)
PLATE_BG = "#F5F1E8"
PLATE_FG = "#14181C"

# Familias por orden de preferencia. Tk NO avisa cuando una familia no existe: se
# queda en silencio con su fuente por defecto, que en varios sistemas es la bitmap
# `fixed` (monoespaciada) -- y entonces TODA la interfaz se ve como una terminal.
# Por eso se elige en tiempo de ejecucion entre las que Tk realmente enumera, y la
# comparacion es insensible a mayusculas porque segun el backend de fuentes Tk las
# reporta como "Liberation Sans" o como "liberation sans".
_FAMILIAS_SANS = ("Inter", "DejaVu Sans", "Noto Sans", "Liberation Sans", "Cantarell", "Helvetica", "Arial")
_FAMILIAS_MONO = (
    "JetBrains Mono", "DejaVu Sans Mono", "Liberation Mono", "Noto Sans Mono", "Courier",
)

FAMILIA_UI = "TkDefaultFont"
FAMILIA_MONO = "TkFixedFont"

# ---------- escala ----------
#
# Todas las medidas del diseño (fuentes, paddings, anchos de panel) estan escritas para
# una pantalla de 96 DPI. `ESCALA` las lleva a la densidad real del monitor: en uno HiDPI
# de 192 DPI vale 2.0 y la interfaz se ve del mismo tamaño fisico que en cualquier otra
# aplicacion del sistema. Sin esto, un texto de 14 px en 192 DPI se ve como uno de 7.
#
# Se fija una vez en `configure_style()`; por eso las vistas deben llamar `theme.px(...)`
# dentro de sus constructores y no en constantes de modulo, que se evaluarian antes.
DPI_REFERENCIA = 96
_ESCALA_MINIMA, _ESCALA_MAXIMA = 1.0, 3.0
_VARIABLE_ESCALA = "LECTOR_ESCALA_UI"

ESCALA = 1.0


def px(valor: float) -> int:
    """Convierte una medida del diseño (pensada a 96 DPI) en pixeles de esta pantalla."""
    return max(1, round(valor * ESCALA))


def _resolver_escala(root: tk.Tk) -> None:
    """Deduce la escala del DPI de la pantalla, o la toma de LECTOR_ESCALA_UI."""
    global ESCALA

    forzada = os.environ.get(_VARIABLE_ESCALA)
    if forzada:
        try:
            ESCALA = _acotar(float(forzada))
            logger.info("Escala de interfaz forzada por %s: %.2f", _VARIABLE_ESCALA, ESCALA)
            return
        except ValueError:
            logger.warning("%s=%r no es un número; se usa la escala automática", _VARIABLE_ESCALA, forzada)

    dpi = root.winfo_fpixels("1i")
    # Se redondea a multiplos de 0.25 para que los trazos de 1 px caigan en pixeles
    # enteros y los bordes no queden difuminados.
    ESCALA = _acotar(round((dpi / DPI_REFERENCIA) * 4) / 4)
    logger.info("Pantalla de %.0f DPI: escala de interfaz %.2f", dpi, ESCALA)


def _acotar(valor: float) -> float:
    return min(max(valor, _ESCALA_MINIMA), _ESCALA_MAXIMA)


def maximizar(root: tk.Tk) -> None:
    """Abre la ventana ocupando toda la pantalla, conservando la barra de titulo.

    `-zoomed` es lo que entienden los gestores de ventanas de Linux; `state("zoomed")`
    es el equivalente en Windows. Si ninguno esta disponible se cae a una geometria del
    tamaño de la pantalla, que consigue lo mismo aunque el gestor no lo marque como
    "maximizada".
    """
    try:
        root.attributes("-zoomed", True)
        return
    except tk.TclError:
        pass
    try:
        root.state("zoomed")
        return
    except tk.TclError:
        logger.info("El gestor de ventanas no soporta maximizar; se usa el tamaño de la pantalla")
        root.geometry(f"{root.winfo_screenwidth()}x{root.winfo_screenheight()}+0+0")


# Tamaños en PIXELES (negativos en Tk), no en puntos: en puntos, el mismo numero da
# un texto chico o gigante segun el DPI que reporte el servidor grafico, y el layout
# de paneles de ancho fijo se rompe. Escala de producto, razon ~1.2 entre pasos.
_PX_TITULO = -18
_PX_UI = -14
_PX_MONO = -13
_PX_SMALL = -12
_PX_EYEBROW = -11
_PX_PLACA = -30

FONT_UI = (FAMILIA_UI, _PX_UI)
FONT_UI_BOLD = (FAMILIA_UI, _PX_UI, "bold")
FONT_EYEBROW = (FAMILIA_UI, _PX_EYEBROW, "bold")
FONT_SMALL = (FAMILIA_UI, _PX_SMALL)
FONT_TITLE = (FAMILIA_UI, _PX_TITULO, "bold")
FONT_MONO = (FAMILIA_MONO, _PX_MONO)
FONT_MONO_SMALL = (FAMILIA_MONO, _PX_EYEBROW)
FONT_PLATE = (FAMILIA_MONO, _PX_PLACA, "bold")


def _primera_disponible(
    candidatas: tuple[str, ...], disponibles: dict[str, str], respaldo: str
) -> str:
    for candidata in candidatas:
        real = disponibles.get(candidata.lower())
        if real is not None:
            return real
    return respaldo


def _px_fuente(tamano: int) -> int:
    """Escala un tamaño de fuente. En Tk el negativo significa 'esto son pixeles'."""
    return -px(abs(tamano))


def _resolver_fuentes(root: tk.Tk) -> None:
    """Fija las familias reales disponibles en este sistema y su tamaño ya escalado.

    Reasigna los tokens de fuente del modulo, por eso las vistas deben usarlos como
    `theme.FONT_UI` y no importarlos por valor.
    """
    global FAMILIA_UI, FAMILIA_MONO
    global FONT_UI, FONT_UI_BOLD, FONT_EYEBROW, FONT_SMALL, FONT_TITLE
    global FONT_MONO, FONT_MONO_SMALL, FONT_PLATE

    disponibles = {familia.lower(): familia for familia in tkfont.families(root)}
    FAMILIA_UI = _primera_disponible(_FAMILIAS_SANS, disponibles, "TkDefaultFont")
    FAMILIA_MONO = _primera_disponible(_FAMILIAS_MONO, disponibles, "TkFixedFont")

    FONT_UI = (FAMILIA_UI, _px_fuente(_PX_UI))
    FONT_UI_BOLD = (FAMILIA_UI, _px_fuente(_PX_UI), "bold")
    FONT_EYEBROW = (FAMILIA_UI, _px_fuente(_PX_EYEBROW), "bold")
    FONT_SMALL = (FAMILIA_UI, _px_fuente(_PX_SMALL))
    FONT_TITLE = (FAMILIA_UI, _px_fuente(_PX_TITULO), "bold")
    FONT_MONO = (FAMILIA_MONO, _px_fuente(_PX_MONO))
    FONT_MONO_SMALL = (FAMILIA_MONO, _px_fuente(_PX_EYEBROW))
    FONT_PLATE = (FAMILIA_MONO, _px_fuente(_PX_PLACA), "bold")


def configure_style(root: tk.Tk) -> None:
    _resolver_escala(root)
    _resolver_fuentes(root)
    style = ttk.Style(root)
    style.theme_use("clam")
    root.configure(bg=BG)

    style.configure("TFrame", background=BG)
    style.configure("Panel.TFrame", background=PANEL)
    style.configure("TLabel", background=BG, foreground=TEXT, font=FONT_UI)
    style.configure("Panel.TLabel", background=PANEL, foreground=TEXT, font=FONT_UI)
    style.configure(
        "Eyebrow.TLabel", background=PANEL, foreground=TEXT_MUTED, font=FONT_EYEBROW
    )
    style.configure("Muted.TLabel", background=PANEL, foreground=TEXT_MUTED, font=FONT_UI)
    style.configure("Mono.TLabel", background=PANEL, foreground=TEXT, font=FONT_MONO)
    style.configure(
        "Header.TLabel", background=BG, foreground=TEXT, font=FONT_TITLE
    )
    style.configure(
        "Badge.TLabel", background=BG, foreground=ACCENT_GREEN, font=FONT_UI_BOLD
    )
    style.configure(
        "HeaderMono.TLabel", background=BG, foreground=TEXT_MUTED, font=FONT_MONO
    )
    style.configure(
        "Error.TLabel", background=PANEL, foreground=ACCENT_ERROR, font=FONT_UI_BOLD
    )
    style.configure(
        "Group.TFrame", background=PANEL, bordercolor=BORDER, relief="solid"
    )
    style.configure(
        "GroupTitle.TLabel", background=PANEL, foreground=TEXT_MUTED, font=FONT_EYEBROW
    )

    # El combobox de clam ignora varios colores si no se mapean por estado: sin esto
    # el campo queda blanco con texto negro en cuanto es readonly.
    style.configure(
        "TCombobox",
        fieldbackground=BG,
        background=PANEL,
        foreground=TEXT,
        arrowcolor=TEXT_MUTED,
        bordercolor=BORDER,
        lightcolor=BORDER,
        darkcolor=BORDER,
        padding=px(6),
        font=FONT_UI,
    )
    style.map(
        "TCombobox",
        fieldbackground=[("readonly", BG)],
        foreground=[("readonly", TEXT)],
        selectbackground=[("readonly", BG)],
        selectforeground=[("readonly", TEXT)],
        bordercolor=[("focus", ACCENT_AMBER)],
        arrowcolor=[("active", TEXT)],
    )
    # La lista desplegable es un Listbox de Tk clasico: no la alcanza ttk.Style.
    root.option_add("*TCombobox*Listbox.background", PANEL)
    root.option_add("*TCombobox*Listbox.foreground", TEXT)
    root.option_add("*TCombobox*Listbox.selectBackground", ACCENT_AMBER)
    root.option_add("*TCombobox*Listbox.selectForeground", PLATE_FG)
    root.option_add("*TCombobox*Listbox.font", FONT_UI)

    style.configure(
        "TRadiobutton",
        background=PANEL,
        foreground=TEXT,
        font=FONT_UI,
        indicatorbackground=BG,
        indicatorforeground=ACCENT_AMBER,
        bordercolor=BORDER,
        lightcolor=BORDER,
        darkcolor=BORDER,
    )
    style.map(
        "TRadiobutton",
        background=[("active", PANEL)],
        indicatorbackground=[("selected", ACCENT_AMBER), ("active", BORDER)],
    )

    style.configure("TButton", background=BORDER, foreground=TEXT, font=FONT_UI)
    style.configure(
        "Capture.TButton",
        background=ACCENT_AMBER,
        foreground=PLATE_FG,
        font=FONT_UI_BOLD,
        padding=px(12),
    )
    style.map("Capture.TButton", background=[("active", "#F5C15C")])

    style.configure(
        "Preset.TButton",
        background=PANEL,
        foreground=TEXT,
        font=FONT_SMALL,
        padding=(px(12), px(7)),
        bordercolor=BORDER,
        relief="solid",
        anchor="w",
        justify="left",
    )
    style.map("Preset.TButton", background=[("active", BORDER)])
    style.configure(
        "PresetActive.TButton",
        background=PANEL,
        foreground=ACCENT_AMBER,
        font=(FAMILIA_UI, _px_fuente(_PX_SMALL), "bold"),
        padding=(px(12), px(7)),
        bordercolor=ACCENT_AMBER,
        relief="solid",
        anchor="w",
        justify="left",
    )
    style.map("PresetActive.TButton", background=[("active", BORDER)])

    style.configure(
        "Horizontal.TScale",
        background=PANEL,
        troughcolor=BG,
        bordercolor=BORDER,
        lightcolor=ACCENT_AMBER,
        darkcolor=ACCENT_AMBER,
        sliderthickness=px(14),
    )

    _configure_camera_styles(style)


def _configure_camera_styles(style: ttk.Style) -> None:
    """Estilos propios de la pestaña de cámaras, sobre la misma paleta."""
    # clam dibuja el marco del cliente con lightcolor/darkcolor: sin igualarlos al
    # fondo queda un reborde claro alrededor de la pestaña.
    style.configure(
        "Notebook.TNotebook",
        background=BG,
        borderwidth=0,
        tabmargins=(px(16), px(8), px(16), 0),
        bordercolor=BG,
        lightcolor=BG,
        darkcolor=BG,
    )
    style.configure(
        "Notebook.TNotebook.Tab",
        background=BG,
        foreground=TEXT_MUTED,
        font=FONT_UI,
        padding=(px(18), px(8)),
        borderwidth=0,
    )
    style.map(
        "Notebook.TNotebook.Tab",
        background=[("selected", PANEL)],
        foreground=[("selected", TEXT), ("active", TEXT)],
    )

    # Tarjeta: fondo un escalon por encima del panel para que se lea como objeto.
    # `CardPlain` es para los contenedores DENTRO de la tarjeta: mismo fondo, sin borde
    # propio (si no, cada fila interna dibuja su propio rectangulo).
    style.configure("CardPlain.TFrame", background=PANEL_ALT)
    style.configure("Card.TFrame", background=PANEL_ALT, bordercolor=BORDER, relief="solid")
    style.configure("CardActive.TFrame", background=PANEL_ALT, bordercolor=ACCENT_AMBER, relief="solid")
    style.configure("Card.TLabel", background=PANEL_ALT, foreground=TEXT, font=FONT_UI)
    style.configure("CardTitle.TLabel", background=PANEL_ALT, foreground=TEXT, font=FONT_UI_BOLD)
    style.configure(
        "CardTitleOff.TLabel", background=PANEL_ALT, foreground=TEXT_MUTED, font=FONT_UI_BOLD
    )
    style.configure("CardMuted.TLabel", background=PANEL_ALT, foreground=TEXT_MUTED, font=FONT_SMALL)
    style.configure(
        "CardMono.TLabel", background=PANEL_ALT, foreground=TEXT_MUTED, font=FONT_MONO_SMALL
    )
    style.configure("CardOk.TLabel", background=PANEL_ALT, foreground=ACCENT_GREEN, font=FONT_SMALL)
    style.configure("CardError.TLabel", background=PANEL_ALT, foreground=ACCENT_ERROR, font=FONT_SMALL)
    style.configure("CardLive.TLabel", background=PANEL_ALT, foreground=ACCENT_AMBER, font=FONT_EYEBROW)

    style.configure(
        "CardAction.TButton", background=PANEL_ALT, foreground=TEXT_MUTED, font=FONT_SMALL,
        padding=(px(8), px(4)), bordercolor=BORDER, relief="solid",
    )
    style.map(
        "CardAction.TButton",
        background=[("active", BORDER)],
        foreground=[("active", TEXT)],
    )
    style.configure(
        "CardDanger.TButton", background=PANEL_ALT, foreground=ACCENT_ERROR, font=FONT_SMALL,
        padding=(px(8), px(4)), bordercolor=BORDER, relief="solid",
    )
    style.map("CardDanger.TButton", background=[("active", BORDER)])

    style.configure(
        "Primary.TButton",
        background=ACCENT_AMBER,
        foreground=PLATE_FG,
        font=FONT_UI_BOLD,
        padding=(px(12), px(8)),
    )
    style.map("Primary.TButton", background=[("active", "#F5C15C"), ("disabled", BORDER)])

    style.configure(
        "TEntry",
        fieldbackground=BG,
        foreground=TEXT,
        insertcolor=TEXT,
        bordercolor=BORDER,
        lightcolor=BORDER,
        darkcolor=BORDER,
        padding=px(6),
    )
    style.map("TEntry", bordercolor=[("focus", ACCENT_AMBER)])

    style.configure(
        "Camera.Horizontal.TProgressbar",
        background=ACCENT_AMBER,
        troughcolor=BORDER,
        bordercolor=BORDER,
        lightcolor=ACCENT_AMBER,
        darkcolor=ACCENT_AMBER,
    )
