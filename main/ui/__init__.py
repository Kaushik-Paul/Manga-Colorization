"""The Gradio frontend: page layout, event handlers, HTML rendering and assets.

    layout.py    build_ui(): the components and their event wiring
    handlers.py  Handlers (what each event does), Services (the backend it talks to)
    render.py    HTML for job cards, the status bar and the Library tab (pure, testable)
    assets.py    theme, CSS and the page-head script

`main/app.py` builds the backend (storage, job store, worker, quota) and calls `build_ui`.
"""

from main.ui.handlers import CallTimes, Services
from main.ui.layout import build_ui

__all__ = ["CallTimes", "Services", "build_ui"]
