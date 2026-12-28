"""The Gradio page: components and how their events reach `Handlers`."""

from __future__ import annotations

from collections.abc import Callable

import gradio as gr

from main.ui.assets import CSS, HEAD, THEME
from main.ui.handlers import PRESET_LABELS, Handlers, Services, keep_original_name

SESSION_KEY = "manga-colorizer-session"
# BrowserState's secret ships in the page config, so it protects nothing; the session token's
# own HMAC is what counts. It only has to be stable so stored sessions survive restarts.
BROWSER_STATE_SECRET = "manga-colorizer-browser-state-v1"

BRAND = """
<div class="mc-brand">
  <div class="mc-logo">🎨</div>
  <div><h1 class="mc-title">Manga Colorizer</h1>
  <p class="mc-sub">ZIP/CBZ in, colored ZIP/CBZ out · same name, same pages</p></div>
</div>"""

LOGIN_HEAD = """
<div class="mc-login-head">
  <div class="mc-logo">🎨</div>
  <h1>Manga Colorizer</h1>
  <p>Enter the password to continue.<br>This device stays signed in for 30 days.</p>
</div>"""


def build_ui(services: Services, register_apis: Callable[[], None] | None = None) -> gr.Blocks:
    """The whole page. `register_apis` runs inside the Blocks context, for hidden API endpoints."""
    h = Handlers(services)
    # Gradio's upload route is open to anyone who can reach the Space (it is public), so files
    # that never become a job are swept from its cache: every 30 min, anything older than 2 h.
    # Job files live in settings.work_dir and the bucket, which this doesn't touch.
    with gr.Blocks(
        title="Manga Colorizer", theme=THEME, css=CSS, head=HEAD, delete_cache=(1800, 7200)
    ) as demo:
        session = gr.BrowserState("", storage_key=SESSION_KEY, secret=BROWSER_STATE_SECRET)
        selected = gr.State(None)
        last_sig = gr.State("")
        timer = gr.Timer(2.0, active=False)

        with gr.Column(visible=True, elem_classes="mc-login-wrap") as login_view:
            with gr.Column(elem_classes=["mc-panel", "mc-login"]):
                gr.HTML(LOGIN_HEAD)
                password = gr.Textbox(
                    label="Password", type="password", placeholder="Password", show_label=False, autofocus=True
                )
                login_btn = gr.Button("Unlock", variant="primary", size="lg")
                login_error = gr.Markdown(visible=False, elem_classes="mc-login-error")

        with gr.Column(visible=False) as app_view:
            with gr.Row(elem_classes="mc-header", equal_height=True):
                gr.HTML(BRAND)
                logout_btn = gr.Button("Log out", size="sm", variant="secondary", scale=0, min_width=90)
            stats = gr.HTML(elem_id="mc-stats-src", elem_classes="mc-hidden")
            gr.HTML('<div id="mc-stats-view"></div>')  # patched in place from the hidden copy
            with gr.Tabs(elem_classes="mc-tabs"):
                with gr.Tab("Colorize"):
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=4, elem_classes="mc-panel"):
                            gr.HTML(
                                "<h2 class='mc-panel-title'>New archive</h2><p class='mc-panel-sub'>"
                                "ZIP or CBZ, one or several. Pages that are already colored (like the cover) guide "
                                "the colors and stay unchanged.</p>"
                            )
                            uploads = keep_original_name(
                                gr.File(
                                    label="Archives",
                                    file_count="multiple",
                                    file_types=[".zip", ".cbz"],
                                    type="filepath",
                                    elem_classes="mc-upload",
                                )
                            )
                            upload_info = gr.Markdown(visible=False, elem_classes="mc-note")
                            with gr.Accordion("Options", open=False):
                                preset = gr.Radio(
                                    list(PRESET_LABELS), value="Subtle", label="Color boost",
                                    info="Richer, deeper colors after colorizing (no extra GPU time)",
                                )  # fmt: skip
                                variety = gr.Checkbox(
                                    value=False, label="Background variety",
                                    info="Borrow colors from a generic scene library so backgrounds aren't all alike",
                                )  # fmt: skip
                                chain = gr.Checkbox(
                                    value=False, label="Carry colors from page to page (experimental)",
                                    info="Uses recent pages as extra references; about 13% more GPU time",
                                )  # fmt: skip
                            start_btn = gr.Button("Start colorizing", variant="primary", size="lg")
                            gr.Markdown(
                                "Jobs run on the server: close the tab whenever you like and check back from "
                                "any device. Files are kept for 30 days.",
                                elem_classes="mc-note",
                            )
                        with gr.Column(scale=6, elem_classes="mc-panel"):
                            gr.HTML("<h2 class='mc-panel-title'>Archives</h2>")
                            jobs_html = gr.HTML(elem_id="mc-jobs-src", elem_classes="mc-hidden")
                            gr.HTML('<div id="mc-jobs-view"></div>')  # see assets.HEAD

                with gr.Tab("Library") as library_tab:
                    with gr.Column(elem_classes="mc-panel"):
                        library_html = gr.HTML()

            # A drawer fixed to the right edge (a full-screen sheet on phones, see `assets.CSS`), so it
            # opens beside the list in either tab instead of below it, with no scrolling and no
            # change to the page's width. The list stays usable: another Preview switches archives.
            with gr.Column(visible=False, elem_id="mc-preview", elem_classes="mc-panel") as preview_view:
                with gr.Row(equal_height=False, elem_classes="mc-preview-head"):
                    preview_title = gr.HTML()
                    close_btn = gr.Button(
                        "Close", size="sm", variant="secondary", scale=0, min_width=80, elem_id="mc-preview-close"
                    )
                with gr.Row(equal_height=False, elem_classes="mc-preview-body"):
                    gallery = gr.Gallery(
                        show_label=False, columns=2, height=560, allow_preview=False, object_fit="contain",
                        scale=2, min_width=220, elem_id="mc-preview-gallery",
                    )  # fmt: skip
                    slider = gr.ImageSlider(
                        label="Original / colored", height=560, scale=3, type="pil", min_width=280,
                        elem_id="mc-preview-slider",
                    )  # fmt: skip

            # Job-card buttons (HTML) talk to these through the page script in assets.HEAD.
            action_box = gr.Textbox(elem_id="mc-action", elem_classes="mc-hidden", show_label=False)
            action_btn = gr.Button(elem_id="mc-action-go", elem_classes="mc-hidden")
            # Machine-readable receipt from `start` (per-archive accepted job_id or rejection reason).
            start_receipt = gr.JSON(value=None, elem_id="mc-start-receipt", elem_classes="mc-hidden", show_label=False)

        view_outputs = [login_view, app_view, timer, login_error]
        refresh_io = dict(inputs=[session, selected, last_sig], outputs=[jobs_html, stats, last_sig])

        demo.load(h.restore, inputs=session, outputs=[*view_outputs, session]).then(h.refresh, **refresh_io)
        for trigger in (login_btn.click, password.submit):
            trigger(
                h.login, inputs=password, outputs=[*view_outputs, password, session], concurrency_limit=None
            ).then(lambda: "", outputs=last_sig).then(h.refresh, **refresh_io)
        logout_btn.click(h.logout, outputs=[*view_outputs, session, last_sig])
        timer.tick(h.refresh, **refresh_io, queue=False, show_progress="hidden")
        uploads.change(
            h.describe_uploads, inputs=[uploads, session], outputs=upload_info, queue=False, show_progress="hidden"
        )
        start_btn.click(
            h.start, inputs=[uploads, preset, variety, chain, session], outputs=[uploads, upload_info, start_receipt],
            concurrency_limit=2,
        ).then(h.refresh, **refresh_io)  # fmt: skip
        action_btn.click(
            h.job_action,
            inputs=[action_box, session, selected],
            outputs=[selected, preview_view, gallery, slider, preview_title],
            concurrency_limit=4,
        ).then(lambda: "", outputs=last_sig).then(h.refresh, **refresh_io).then(
            h.render_library, inputs=[session, selected], outputs=library_html, show_progress="hidden"
        )
        library_tab.select(
            h.render_library, inputs=[session, selected], outputs=library_html, show_progress="hidden"
        )
        gallery.select(h.select_page, inputs=[selected, session], outputs=slider)
        close_btn.click(h.close_preview, outputs=[selected, preview_view, gallery, slider]).then(
            lambda: "", outputs=last_sig
        ).then(h.refresh, **refresh_io).then(
            h.render_library, inputs=[session, selected], outputs=library_html, show_progress="hidden"
        )

        if register_apis:
            register_apis()
    return demo
