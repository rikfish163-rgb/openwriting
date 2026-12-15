"""OpenWriting interactive studio engine, web server, and CLI helpers."""

from __future__ import annotations

from openwriting.app.engine import (
    CheckpointRegistry,
    GenerationRequest,
    GenerationResponse,
    OpenWritingEngine,
    OpenWritingService,
    build_sample_reference_photo,
    parse_hex_or_rgb_to_linear,
    parse_plot_points_text,
    parse_table_csv,
    render_template_background,
)
from openwriting.app.server import (
    build_studio_html,
    create_http_server,
    launch_gradio_if_available,
    render_sufficiency_card_html,
    serve_web_app,
)

__all__ = [
    "CheckpointRegistry",
    "GenerationRequest",
    "GenerationResponse",
    "OpenWritingEngine",
    "OpenWritingService",
    "build_sample_reference_photo",
    "parse_hex_or_rgb_to_linear",
    "parse_table_csv",
    "parse_plot_points_text",
    "render_template_background",
    "build_studio_html",
    "create_http_server",
    "launch_gradio_if_available",
    "render_sufficiency_card_html",
    "serve_web_app",
]
