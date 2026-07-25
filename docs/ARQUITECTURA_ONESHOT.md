# Arquitectura — softscript-camaras-controller-gcb-prod003 (one-shot)

| Campo | Valor |
|--------|--------|
| **Actualizado** | 2026-07-25 |
| **Modo de captura** | One-shot (frame completo, **sin ROI**) |
| **Contrato parking** | ALPR v1 — `parking-system-gcb-backend-prod002/docs/contrato-alpr-v1.md` |
| **Referencia agente anterior** | `C:\Users\gcbso\Documents\estacionamiento\CAMARAS\softscript-camaras-controller-gcb-prod002` (solo referencia; no es la base de visión) |
| **Config** | JSON en `data/` (`config.json`, `cameras.json`) |

---

## 1. Visión de sistemas (parking ↔ edge)

El backend **no conoce** al agente por nombre. El acoplamiento es contractual (HTTP + opcional Reverb).

```mermaid
flowchart LR
  subgraph Operador
    FE[Frontend React<br/>OperadorIngresoPage]
  end

  subgraph Cloud["Parking backend (Laravel)"]
    API["/api/v1<br/>auth:api Passport"]
    ORD[captura_placa_ordenes]
    MOV[movimientos<br/>origen_captura + capture_event_id]
    RV[Reverb]
  end

  subgraph Edge["prod003 — PC cámaras"]
    RUN[HeadlessAgent<br/>agent_main.py]
    POL[OrderPollerSupervisor]
    OS[OneShotOrderHandler]
    VIS[YOLO + fast-plate-ocr]
    CLI[ParkingClient]
    CAM[GStreamer RTSP]
  end

  FE -->|POST /captura-placa/ordenes| API
  API --> ORD
  API -.->|Reverb .capture.start<br/>fase J futura| POL
  RUN --> POL
  RUN --> OS
  POL -->|GET pendientes + POST tomar| API
  POL -->|event_id| OS
  OS --> CAM
  OS --> VIS
  OS -->|POST recibir / sin-lectura| CLI
  CLI --> API
  API --> ORD
  API --> RV
  RV -->|placa.camara.recibida| FE
  API --> MOV
```

---

## 2. Secuencia one-shot (flujo feliz)

```mermaid
sequenceDiagram
  participant Op as Operador FE
  participant API as Parking API
  participant Pol as Poller prod003
  participant OS as OneShotHandler
  participant Cam as Cámara RTSP
  participant AI as YOLO + OCR
  participant Op2 as Operador FE

  Op->>API: POST /captura-placa/ordenes
  API-->>Op: event_id + estado pendiente
  loop cada 2s
    Pol->>API: GET /ordenes/pendientes
    API-->>Pol: [{event_id,...}]
  end
  Pol->>API: POST /ordenes/{eventId}/tomar {agente_id}
  API-->>Pol: en_proceso
  Pol->>OS: handle_order(camera, event_id)
  OS->>Cam: abrir / get_latest_frame
  Cam-->>OS: frame BGR
  OS->>AI: run_oneshot(frame)
  AI-->>OS: placa + confidence
  alt conf >= ocr_min_confidence
    OS->>API: POST /placa-camara/recibir
    API->>Op2: Reverb .placa.camara.recibida
  else sin placa / conf baja
    OS->>API: POST /placa-camara/sin-lectura
  end
```

---

## 3. Módulos internos de prod003

```mermaid
flowchart TB
  subgraph Entrypoints["Entrypoints"]
    GUIAPP[gui.py / UI tkinter<br/>operación y prueba]
    HEAD[agent_main.py<br/>producción headless]
  end

  subgraph Agent["src/agent/"]
    RUN[HeadlessAgent runner]
  end

  subgraph UI["ui/"]
    MON[MonitorView]
    CAMS[CamerasView]
  end

  subgraph Domain["src/ — dominio y visión"]
    CREPO[CameraRepository]
    CMAN[CameraManager]
    CAMM[Camera]
    VS[VideoSource GStreamer]
    DET[detector YOLO]
    OCR[ocr fast-plate-ocr]
    ONE[oneshot.run_oneshot]
    OSH[oneshot_order_handler]
  end

  subgraph Integration["src/integration/ — frontera parking"]
    CFG[config.json loader]
    BR[ParkingBridge]
    PCL[ParkingClient aiohttp]
    POL[order_poller]
    SUP[poller_supervisor]
    PEV[PendingCaptureEventStore]
  end

  subgraph Data["data/ gitignored"]
    CJ[config.json]
    CAMJ[cameras.json]
  end

  HEAD --> RUN
  RUN --> SUP
  RUN --> OSH
  RUN --> CMAN
  RUN --> DET
  RUN --> OCR
  GUIAPP --> MON
  GUIAPP --> CAMS
  GUIAPP --> SUP
  GUIAPP --> OSH
  CAMS --> CREPO
  MON --> CMAN
  MON --> ONE
  CREPO --> CAMJ
  CREPO --> CAMM
  CMAN --> VS
  OSH --> CMAN
  OSH --> ONE
  OSH --> BR
  ONE --> DET
  ONE --> OCR
  SUP --> POL
  SUP --> OSH
  POL --> PCL
  BR --> PCL
  BR --> PEV
  CFG --> CJ
  PCL --> CFG
```

---

## 4. Capas y responsabilidades

| Capa | Qué hace | Qué **no** hace |
|---|---|---|
| `agent_main.py` + `src/agent/` | Proceso de producción: modelos + pollers + one-shot + apagado ordenado | No depende de tkinter |
| `ui/` + `gui.py` | Operación, preview, CRUD cámaras, feedback one-shot | No es requisito de ejecución en edge |
| `src/oneshot*.py` | Una disparada: frame → placa/confidence | No conoce HTTP ni ROI |
| `src/detector.py` / `ocr.py` | Inferencia OpenVINO | No hablan con Laravel |
| `src/camera*` / `video_source` | RTSP, persistencia de cámaras | No envían placas |
| `src/integration/` | Contrato ALPR v1, pollers, retries, event_id local | No hace visión |
| `data/*.json` | Secretos y config de sede | No se versiona |

**Principio:** la paridad con prod002 es de **contrato HTTP**, no de pipeline de visión. prod003 es one-shot sobre frame completo; no hay gate ROI ni loop continuo con throttle.

---

## 5. Despliegue headless (edge)

```mermaid
flowchart LR
  EX[config.example.json] -->|copiar| CFG[data/config.json]
  CAMS[cameras.json] --> REPO[CameraRepository]
  CFG --> RUN[python agent_main.py]
  REPO --> RUN
  RUN --> LOG[logs/agent.log rotativo]
  NSSM[NSSM / Task Scheduler] -->|reinicio| RUN
```

Comando típico:

```bash
python agent_main.py --log-file logs/agent.log --detector-variant fp16
```

En Windows, `scripts/run_agent_headless.bat` + NSSM (`AppRestartDelay`) cubre reinicio automático (fase D.3).

---

## 6. Configuración (`data/config.json`)

```mermaid
flowchart LR
  EX[config.example.json<br/>versionado] -->|copiar en edge| CFG[data/config.json]
  CFG --> PCL[ParkingClient]
  CFG --> OSH[OneShotHandler]
  CFG --> SUP[PollerSupervisor]

  CFG --- U1[parking_api_base_url<br/>…/api/v1]
  CFG --- U2[parking_api_token]
  CFG --- U3[ocr_min_confidence]
  CFG --- U4[yolo_conf]
  CFG --- U5[continuous_capture_enabled=false]
  CFG --- U6[order_poll_interval_seconds]
```

---

## 7. Estado de implementación

| Bloque | Estado |
|---|---|
| Contrato v1 congelado (backend tests) | Hecho |
| Cliente HTTP + poller + bridge | Hecho |
| Camera con sede/puerta/tipo (sin ROI) | Hecho |
| One-shot auto al recibir orden | Hecho |
| Umbral `ocr_min_confidence` en JSON | Hecho |
| Runner headless (`agent_main.py`) | Hecho |
| Eventos greppables (`alpr.events`) | Hecho |
| `agente_id` = `alpr-p3-{codigo_lugar}` | Hecho |
| Cliente Reverb | Pendiente (fase J) |
| Canary por puerta en producción | Pendiente (fase H) |

---

## 8. Qué no es esta arquitectura

- **No** es el pipeline continuo de prod002 (`ROI`, `THROTTLE`, votos 3/5, `MIN_RATIO_*`).
- **No** depende de BigQuery para la config de cámaras (usa `data/cameras.json`).
- **No** usa `.env` para el parking (usa `data/config.json`).
- La GUI es herramienta de operación/prueba; el artefacto de producción es `agent_main.py`.
