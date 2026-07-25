"""Tarjeta de una cámara en la lista de administración.

Widget de presentación: recibe una `Camera`, el resultado de su última prueba y
callbacks; no conoce el repositorio ni el manager. Reutilizable tal cual el día que
la lista se convierta en un mosaico.
"""

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable
from tkinter import ttk

from src.camera import Camera
from src.camera_probe import ProbeResult
from ui import theme

# Estados de conexión: se muestran los tres, incluido "sin verificar", porque el
# sistema no sondea en segundo plano y afirmar "conectada" sin haberlo comprobado
# sería mentir.
_ESTADO_SIN_VERIFICAR = "Sin verificar"

_ENVOLTURA_TEXTO = 280  # medida del diseño (96 DPI); se escala al usarla


class CameraCard(ttk.Frame):
    """Una cámara de la lista: estado, datos y acciones.

    Un clic en el cuerpo (o Enter con el foco puesto) abre la cámara en el visor; los
    botones de la fila inferior no propagan ese clic.
    """

    def __init__(
        self,
        parent: tk.Misc,
        camara: Camera,
        *,
        probe: ProbeResult | None,
        en_vivo: bool,
        probando: bool,
        al_abrir: Callable[[str], None],
        al_editar: Callable[[str], None],
        al_probar: Callable[[str], None],
        al_alternar_habilitada: Callable[[str], None],
        al_eliminar: Callable[[str], None],
    ) -> None:
        super().__init__(
            parent,
            style="CardActive.TFrame" if en_vivo else "Card.TFrame",
            borderwidth=1,
            padding=theme.px(14),
        )
        self.camara = camara
        self._al_abrir = al_abrir
        self._al_editar = al_editar
        self._al_probar = al_probar
        self._al_alternar = al_alternar_habilitada
        self._al_eliminar = al_eliminar
        self._en_vivo = en_vivo
        self._confirmando_baja = False

        self.configure(takefocus=True)
        self._build(probe, en_vivo=en_vivo, probando=probando)
        self._construir_acciones()
        self._bind_interaccion()

    # ---------- construccion ----------

    def _build(self, probe: ProbeResult | None, *, en_vivo: bool, probando: bool) -> None:
        habilitada = self.camara.habilitada

        cabecera = ttk.Frame(self, style="CardPlain.TFrame")
        cabecera.pack(fill="x")

        self.punto = tk.Label(
            cabecera,
            text="●",
            bg=theme.PANEL_ALT,
            fg=self._color_estado(probe, habilitada),
            font=theme.FONT_UI,
        )
        self.punto.pack(side="left", padx=(0, theme.px(8)))
        ttk.Label(
            cabecera,
            text=self.camara.nombre,
            style="CardTitle.TLabel" if habilitada else "CardTitleOff.TLabel",
        ).pack(side="left")
        if en_vivo:
            ttk.Label(cabecera, text="EN VIVO", style="CardLive.TLabel").pack(side="right")
        elif not habilitada:
            ttk.Label(cabecera, text="DESHABILITADA", style="CardMuted.TLabel").pack(side="right")

        if self.camara.ubicacion:
            ttk.Label(self, text=self.camara.ubicacion, style="CardMuted.TLabel").pack(
                anchor="w", pady=(theme.px(4), 0)
            )
        ttk.Label(
            self,
            text=(
                f"Sede {self.camara.id_sede} · Puerta {self.camara.id_puerta} · "
                f"{self.camara.tipo_camara}"
                + (f" · {self.camara.codigo_lugar}" if self.camara.codigo_lugar else "")
            ),
            style="CardMuted.TLabel",
        ).pack(anchor="w", pady=(theme.px(2), 0))
        ttk.Label(self, text=self.camara.url_enmascarada, style="CardMono.TLabel").pack(
            anchor="w", pady=(theme.px(6), 0)
        )

        self.estado_slot = ttk.Frame(self, style="CardPlain.TFrame")
        self.estado_slot.pack(fill="x", pady=(theme.px(8), theme.px(10)))
        self._pintar_estado(probe, probando=probando)

        self.acciones = ttk.Frame(self, style="CardPlain.TFrame")
        self.acciones.pack(fill="x")

    def _pintar_estado(self, probe: ProbeResult | None, *, probando: bool) -> None:
        for hijo in self.estado_slot.winfo_children():
            hijo.destroy()

        if probando:
            ttk.Label(self.estado_slot, text="Probando conexión…", style="CardMuted.TLabel").pack(
                anchor="w"
            )
            barra = ttk.Progressbar(
                self.estado_slot,
                mode="indeterminate",
                style="Camera.Horizontal.TProgressbar",
            )
            barra.pack(fill="x", pady=(theme.px(4), 0))
            barra.start(12)
            return

        if probe is None:
            texto, estilo = _ESTADO_SIN_VERIFICAR, "CardMuted.TLabel"
        else:
            texto, estilo = probe.mensaje, "CardOk.TLabel" if probe.ok else "CardError.TLabel"
        ttk.Label(
            self.estado_slot, text=texto, style=estilo,
            wraplength=theme.px(_ENVOLTURA_TEXTO), justify="left",
        ).pack(anchor="w")

    def _color_estado(self, probe: ProbeResult | None, habilitada: bool) -> str:
        if not habilitada or probe is None:
            return theme.TEXT_MUTED
        return theme.ACCENT_GREEN if probe.ok else theme.ACCENT_ERROR

    def _construir_acciones(self) -> None:
        """(Re)dibuja la fila de acciones en su estado normal.

        Dos filas de dos: con cuatro botones en una sola, las etiquetas se cortan
        ("Deshabilitar" queda en "Desha") en cuanto la tarjeta se angosta.
        """
        for hijo in self.acciones.winfo_children():
            hijo.destroy()
        self._confirmando_baja = False
        camera_id = self.camara.id

        botones = [
            ("Editar", "CardAction.TButton", lambda: self._al_editar(camera_id)),
            ("Probar conexión", "CardAction.TButton", lambda: self._al_probar(camera_id)),
            (
                "Deshabilitar" if self.camara.habilitada else "Habilitar",
                "CardAction.TButton",
                lambda: self._al_alternar(camera_id),
            ),
            ("Eliminar", "CardDanger.TButton", self._pedir_confirmacion),
        ]
        for indice, (texto, estilo, accion) in enumerate(botones):
            ttk.Button(self.acciones, text=texto, style=estilo, command=accion).grid(
                row=indice // 2, column=indice % 2, sticky="ew",
                padx=(0, theme.px(6)), pady=(0, theme.px(4)),
            )
        self.acciones.columnconfigure(0, weight=1, uniform="acciones")
        self.acciones.columnconfigure(1, weight=1, uniform="acciones")

    def _bind_interaccion(self) -> None:
        # Abrir en el visor: clic en el cuerpo de la tarjeta o Enter/Espacio con el foco.
        for widget in self._widgets_del_cuerpo():
            widget.bind("<Button-1>", self._on_click)
        self.bind("<Return>", self._on_click)
        self.bind("<space>", self._on_click)
        self.bind("<FocusIn>", lambda _e: self._resaltar(True))
        self.bind("<FocusOut>", lambda _e: self._resaltar(False))
        self.bind("<Enter>", lambda _e: self._resaltar(True))
        self.bind("<Leave>", lambda _e: self._resaltar(False))

    def _widgets_del_cuerpo(self) -> list[tk.Misc]:
        """Todo lo clicable menos la fila de acciones (sus botones tienen lo suyo)."""
        widgets: list[tk.Misc] = [self]
        pendientes: list[tk.Misc] = [self]
        while pendientes:
            actual = pendientes.pop()
            for hijo in actual.winfo_children():
                if hijo is self.acciones:
                    continue
                widgets.append(hijo)
                pendientes.append(hijo)
        return widgets

    # ---------- interaccion ----------

    def _on_click(self, _event: tk.Event | None = None) -> None:
        if self._confirmando_baja:
            return
        self.focus_set()
        self._al_abrir(self.camara.id)

    def _resaltar(self, activo: bool) -> None:
        if self._en_vivo:
            return  # el borde ámbar ya significa "en vivo"; no se pisa con el hover
        self.configure(style="CardActive.TFrame" if activo else "Card.TFrame")

    def _pedir_confirmacion(self) -> None:
        """Confirmación en la propia tarjeta: un modal para esto sería de más."""
        for hijo in self.acciones.winfo_children():
            hijo.destroy()
        self._confirmando_baja = True

        ttk.Label(
            self.acciones,
            text=f"¿Eliminar «{self.camara.nombre}»? No se puede deshacer.",
            style="CardMuted.TLabel",
            wraplength=theme.px(_ENVOLTURA_TEXTO),
            justify="left",
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, theme.px(6)))
        ttk.Button(
            self.acciones, text="Cancelar", style="CardAction.TButton",
            command=self._construir_acciones,
        ).grid(row=1, column=0, sticky="ew", padx=(0, theme.px(6)))
        ttk.Button(
            self.acciones, text="Sí, eliminar", style="CardDanger.TButton",
            command=lambda: self._al_eliminar(self.camara.id),
        ).grid(row=1, column=1, sticky="ew")
