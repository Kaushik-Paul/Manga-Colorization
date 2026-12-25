"""Theme, CSS and the page-head script for the Gradio app."""

from __future__ import annotations

import gradio as gr

THEME = gr.themes.Soft(
    primary_hue="indigo",
    secondary_hue="pink",
    neutral_hue="slate",
    radius_size="lg",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
).set(
    body_background_fill="var(--mc-bg)",
    body_background_fill_dark="var(--mc-bg)",
    block_border_width="0px",
    block_shadow="none",
    button_primary_background_fill="linear-gradient(135deg, #6366f1, #ec4899)",
    button_primary_background_fill_hover="linear-gradient(135deg, #4f46e5, #db2777)",
    button_primary_background_fill_dark="linear-gradient(135deg, #6366f1, #ec4899)",
    button_primary_background_fill_hover_dark="linear-gradient(135deg, #818cf8, #f472b6)",
    button_primary_text_color="white",
    button_primary_text_color_dark="white",
)

CSS = """
:root {
  --mc-bg: #f6f7fb;
  --mc-card: #ffffff;
  --mc-border: #e5e7f0;
  --mc-text: #111827;
  --mc-muted: #6b7280;
  --mc-accent: #6366f1;
  --mc-accent-2: #ec4899;
  --mc-ok: #10b981;
  --mc-warn: #f59e0b;
  --mc-bad: #ef4444;
  --mc-shadow: 0 1px 2px rgba(16, 24, 40, .05), 0 8px 24px -12px rgba(16, 24, 40, .12);
}
.dark {
  --mc-bg: #0b0d14;
  --mc-card: #141824;
  --mc-border: #232a3b;
  --mc-text: #e5e7eb;
  --mc-muted: #9ca3af;
  --mc-shadow: 0 1px 2px rgba(0, 0, 0, .4), 0 12px 32px -16px rgba(0, 0, 0, .6);
}
.gradio-container { max-width: 1240px !important; margin: 0 auto !important; }
footer { display: none !important; }
.mc-hidden { display: none !important; }

/* ---------- header ---------- */
.mc-header { display: flex; align-items: center; justify-content: space-between; gap: 16px; padding: 8px 4px 4px; }
.mc-brand { display: flex; align-items: center; gap: 12px; }
.mc-logo { width: 42px; height: 42px; border-radius: 12px; display: grid; place-items: center; font-size: 22px;
  background: linear-gradient(135deg, var(--mc-accent), var(--mc-accent-2)); box-shadow: var(--mc-shadow); }
.mc-title { margin: 0; font-size: 22px; font-weight: 750; letter-spacing: -.02em; color: var(--mc-text); }
.mc-sub { margin: 2px 0 0; color: var(--mc-muted); font-size: 13.5px; }

/* ---------- alert banners ---------- */
.mc-banner { display: flex; align-items: center; justify-content: space-between; gap: 14px; flex-wrap: wrap;
  border-radius: 14px; padding: 12px 16px; margin-bottom: 10px; box-shadow: var(--mc-shadow); }
.mc-banner-danger { background: color-mix(in srgb, var(--mc-bad) 11%, var(--mc-card));
  border: 1px solid color-mix(in srgb, var(--mc-bad) 45%, var(--mc-border)); }
.mc-banner-body { flex: 1 1 320px; min-width: 0; }
.mc-banner-head { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; color: var(--mc-text); font-size: 14px; }
.mc-banner-meta { margin: 4px 0 0; font-size: 12.5px; color: var(--mc-text); word-break: break-word; }
.mc-banner-hint { margin: 3px 0 0; font-size: 12px; color: var(--mc-muted); }
.mc-banner-actions { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; flex: none; }

/* ---------- stat pills ---------- */
.mc-stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px; }
.mc-stat { background: var(--mc-card); border: 1px solid var(--mc-border); border-radius: 14px; padding: 10px 14px;
  box-shadow: var(--mc-shadow); }
.mc-stat-label { font-size: 11.5px; text-transform: uppercase; letter-spacing: .06em; color: var(--mc-muted);
  display: flex; align-items: center; justify-content: space-between; gap: 8px; min-height: 20px; }
.mc-stat-sub { font-size: 12px; color: var(--mc-muted); margin-top: 1px; }
.mc-icon-btn { font: inherit; font-size: 14px; line-height: 1; width: 24px; height: 24px; border-radius: 8px;
  border: 1px solid var(--mc-border); background: transparent; color: var(--mc-muted); cursor: pointer;
  display: inline-grid; place-items: center; padding: 0; transition: color .15s, border-color .15s; }
.mc-icon-btn:hover { color: var(--mc-accent); border-color: var(--mc-accent); }
.mc-icon-btn.mc-spin { animation: mc-rotate .8s linear infinite; }
@keyframes mc-rotate { to { transform: rotate(360deg); } }
.mc-stat-value { font-size: 16px; font-weight: 650; color: var(--mc-text); margin-top: 2px; font-variant-numeric: tabular-nums; }
.mc-stat-live .mc-stat-value::before { content: ""; display: inline-block; width: 8px; height: 8px; border-radius: 50%;
  background: var(--mc-ok); margin-right: 7px; vertical-align: middle; animation: mc-pulse 1.6s infinite; }
.mc-stat-warn .mc-stat-value { color: var(--mc-warn); }
.mc-meter { height: 4px; border-radius: 99px; background: var(--mc-border); margin-top: 8px; overflow: hidden; }
.mc-meter span { display: block; height: 100%; border-radius: 99px;
  background: linear-gradient(90deg, var(--mc-accent), var(--mc-accent-2)); }
.mc-stat-warn .mc-meter span { background: var(--mc-warn); }
@keyframes mc-pulse { 0% { box-shadow: 0 0 0 0 rgba(16,185,129,.6);} 70% { box-shadow: 0 0 0 7px rgba(16,185,129,0);} 100% { box-shadow: 0 0 0 0 rgba(16,185,129,0);} }

/* ---------- panels ---------- */
.mc-panel { background: var(--mc-card) !important; border: 1px solid var(--mc-border) !important;
  border-radius: 18px !important; padding: 18px !important; box-shadow: var(--mc-shadow) !important; }
.mc-panel-title { margin: 0 0 4px; font-weight: 700; font-size: 16px; color: var(--mc-text); }
.mc-panel-sub { margin: 0 0 12px; color: var(--mc-muted); font-size: 13px; }
.mc-upload { min-height: 190px; }
.mc-upload .wrap { font-size: 14px; }

/* ---------- job cards ---------- */
.mc-jobs { display: flex; flex-direction: column; gap: 12px; }
.mc-job { border: 1px solid var(--mc-border); border-radius: 16px; padding: 14px 16px; background: var(--mc-card);
  box-shadow: var(--mc-shadow); transition: border-color .2s, transform .2s; }
.mc-job:hover { border-color: color-mix(in srgb, var(--mc-accent) 45%, var(--mc-border)); }
.mc-job-selected { border-color: var(--mc-accent); box-shadow: 0 0 0 3px color-mix(in srgb, var(--mc-accent) 20%, transparent); }
.mc-job-head { display: flex; align-items: flex-start; justify-content: space-between; gap: 12px; }
.mc-job-name { margin: 0; font-size: 15px; font-weight: 650; color: var(--mc-text); word-break: break-word; line-height: 1.35; }
.mc-chip { flex: none; font-size: 11.5px; font-weight: 650; padding: 3px 10px; border-radius: 99px; white-space: nowrap; }
.mc-chip-queued { background: color-mix(in srgb, var(--mc-muted) 16%, transparent); color: var(--mc-muted); }
.mc-chip-running { background: color-mix(in srgb, var(--mc-accent) 15%, transparent); color: var(--mc-accent); }
.mc-chip-waiting { background: color-mix(in srgb, var(--mc-warn) 18%, transparent); color: var(--mc-warn); }
.mc-chip-done { background: color-mix(in srgb, var(--mc-ok) 16%, transparent); color: var(--mc-ok); }
.mc-chip-failed { background: color-mix(in srgb, var(--mc-bad) 15%, transparent); color: var(--mc-bad); }
.mc-chip-cancelled { background: color-mix(in srgb, var(--mc-muted) 16%, transparent); color: var(--mc-muted); }
.mc-progress { height: 8px; border-radius: 99px; background: var(--mc-border); overflow: hidden; margin: 12px 0 8px; }
.mc-progress span { display: block; height: 100%; border-radius: 99px; transition: width .6s ease;
  background: linear-gradient(90deg, var(--mc-accent), var(--mc-accent-2)); }
.mc-progress-running span { background-size: 200% 100%;
  background-image: linear-gradient(90deg, var(--mc-accent), var(--mc-accent-2), var(--mc-accent));
  animation: mc-flow 2.4s linear infinite; }
.mc-progress-waiting span { background: var(--mc-warn); }
.mc-progress-failed span { background: var(--mc-bad); }
@keyframes mc-flow { from { background-position: 0 0; } to { background-position: -200% 0; } }
.mc-job-detail { display: flex; justify-content: space-between; gap: 12px; font-size: 13px; color: var(--mc-text); margin-top: 6px; }
.mc-job-count { color: var(--mc-muted); font-variant-numeric: tabular-nums; white-space: nowrap; }
.mc-job-meta { font-size: 12px; color: var(--mc-muted); margin-top: 4px; }
.mc-warn { color: var(--mc-warn); }
.mc-bad { color: var(--mc-bad); font-weight: 550; }
.mc-error { margin-top: 8px; font-size: 12px; color: var(--mc-bad); }
.mc-error pre { white-space: pre-wrap; font-size: 11.5px; margin: 6px 0 0; }
.mc-job-actions { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-top: 12px; }
.mc-btn { font: inherit; font-size: 13px; font-weight: 600; line-height: 1.25; border-radius: 10px; padding: 6px 14px;
  cursor: pointer; display: inline-flex; align-items: center; justify-content: center; gap: 6px; box-sizing: border-box;
  height: 34px; border: 1px solid var(--mc-border); background: transparent; color: var(--mc-text);
  text-decoration: none !important; transition: background .15s, border-color .15s, transform .05s; }
.mc-btn:hover { background: color-mix(in srgb, var(--mc-accent) 8%, transparent); border-color: var(--mc-accent); }
.mc-btn:active { transform: translateY(1px); }
.mc-btn-primary { border-color: transparent; color: #fff !important; background: linear-gradient(135deg, var(--mc-accent), var(--mc-accent-2)); }
.mc-btn-primary:hover { filter: brightness(1.08); background: linear-gradient(135deg, var(--mc-accent), var(--mc-accent-2)); }
.mc-btn-danger { color: var(--mc-bad); }
.mc-btn-danger:hover { background: color-mix(in srgb, var(--mc-bad) 10%, transparent); border-color: var(--mc-bad); }
.mc-empty { text-align: center; padding: 40px 20px; color: var(--mc-muted); border: 1.5px dashed var(--mc-border); border-radius: 16px; }
.mc-empty-art { font-size: 40px; margin-bottom: 6px; }
.mc-empty p { margin: 4px 0; }
.mc-jobs-more { margin: 2px 0 0; text-align: center; font-size: 12.5px; color: var(--mc-muted); }

/* ---------- library ---------- */
.mc-lib-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; margin-bottom: 4px; }
.mc-lib-item .mc-job-meta { margin-top: 6px; }
.mc-tabs > .tab-wrapper button, .mc-tabs button[role="tab"] { font-weight: 650; font-size: 14px; }

/* ---------- login ---------- */
.mc-login-wrap { min-height: 78vh; display: grid !important; place-items: center; }
.mc-login { width: min(420px, 92vw); margin: 0 auto; padding: 30px 28px !important; }
.mc-login-head { text-align: center; margin-bottom: 8px; }
.mc-login-head .mc-logo { margin: 0 auto 12px; width: 56px; height: 56px; font-size: 28px; border-radius: 16px; }
.mc-login-head h1 { margin: 0; font-size: 24px; font-weight: 750; letter-spacing: -.02em; color: var(--mc-text); }
.mc-login-head p { margin: 6px 0 0; color: var(--mc-muted); font-size: 14px; }
.mc-login-error p { color: var(--mc-bad) !important; text-align: center; margin: 4px 0 0; font-size: 13px; }
.mc-note, .mc-note * { color: var(--mc-muted) !important; font-size: 12.5px !important; }
.mc-note strong { color: var(--mc-text) !important; }
.mc-note p { margin: 0; }

/* ---------- preview drawer ---------- */
/* While it is open the page scrolls in its own box beside it (`html.mc-split`, see HEAD), so the
   drawer and the page each fill the window. --mc-dw (drawer width) and --mc-vh are set in HEAD. */
#mc-preview { position: fixed !important; z-index: 1000; right: 0; top: 0;
  height: var(--mc-vh, 100vh); width: var(--mc-dw, min(1040px, 64vw)) !important; max-width: none !important;
  margin: 0 !important; overflow-y: auto; border-radius: 18px 0 0 18px !important; flex-wrap: nowrap !important;
  box-shadow: -24px 0 60px -16px rgba(0, 0, 0, .45) !important; animation: mc-drawer-in .2s ease-out; }
@keyframes mc-drawer-in { from { transform: translateX(40px); opacity: 0; } }
.mc-preview-head { align-items: flex-start !important; flex: none !important; }
.mc-preview-body { flex: 1 1 auto !important; min-height: 0; }
#mc-preview-gallery, #mc-preview-slider { height: calc(var(--mc-vh, 100vh) - 150px) !important; min-height: 320px; }
#mc-preview-gallery .gallery-container, #mc-preview-gallery .grid-wrap, #mc-preview-slider .image-container {
  height: 100% !important; max-height: none !important; }
#mc-preview-slider .content img { max-height: 100% !important; }
#mc-preview-gallery .grid-container { grid-template-columns: repeat(2, minmax(0, 1fr)) !important; }
/* Scrolling still works by wheel, touch and keys; the bars only took space. */
#mc-preview, #mc-preview-gallery .grid-wrap { scrollbar-width: none; }
#mc-preview::-webkit-scrollbar, #mc-preview-gallery .grid-wrap::-webkit-scrollbar { display: none; }

@media (max-width: 900px) {
  #mc-preview { left: 0; width: auto !important; border-radius: 0 !important; }
  .mc-preview-body { flex-direction: column !important; flex-wrap: nowrap !important; }
  #mc-preview-slider, #mc-preview-gallery { flex: none !important; }
  #mc-preview-slider { order: -1; height: calc(var(--mc-vh, 100vh) * .62) !important; min-height: 300px; }
  #mc-preview-gallery { height: auto !important; min-height: 0; }
  #mc-preview-gallery .grid-wrap { height: calc(var(--mc-vh, 100vh) * .45) !important; }
}
@media (max-width: 760px) {
  .mc-header { flex-direction: column; align-items: flex-start; }
}
"""

# 1. Live views: the server renders the job list and the status bar into hidden gr.HTML blocks
#    (`#mc-jobs-src`, `#mc-stats-src`). Gradio would replace a visible block's whole innerHTML on
#    every update, which restarts animations and reads as the page reloading every few seconds.
#    Instead this script patches a visible copy in place (`#mc-jobs-view`, `#mc-stats-view`):
#    only changed text and attributes are touched, so progress bars glide and nothing flashes.
#    Children with `data-key` (job cards, stat pills) are matched by key, the rest by position.
# 2. Job-card buttons are plain HTML; one delegated listener forwards a click to a hidden
#    Gradio textbox + button, after an optional confirm().
# 3. The preview drawer: the page beside it scrolls in its own box while it is open, and its
#    width can be dragged (see the comments in the style and the script).
HEAD = """
<style>
/* Here, not in CSS: Gradio prefixes rules inside @media blocks with `.gradio-container .contain`,
   which these (outside that box) can't match.
   Preview drawer width: dragged by the user (--mc-drawer-w, kept in localStorage), always leaving
   600px for the drawer and 340px for the page. */
:root { --mc-vh: 100vh; --mc-dw: clamp(600px, var(--mc-drawer-w, min(1040px, 64vw)), calc(100vw - 340px)); }
@supports (height: 100dvh) { :root { --mc-vh: 100dvh; } }
/* While the preview is open, the page scrolls in its own box left of the drawer: the list stays in
   view, another Preview click switches archives, and nothing scrolls the window (see the script). */
html.mc-split .gradio-container { position: fixed !important; top: 0; bottom: 0; left: 0; right: var(--mc-dw);
  max-width: none !important; margin: 0 !important; overflow-y: auto !important; overscroll-behavior: contain; }
html.mc-split .gradio-container { scrollbar-width: none; }
html.mc-split .gradio-container::-webkit-scrollbar { display: none; }
#mc-resize { display: none; }
@media (max-width: 900px) { html.mc-split .gradio-container { right: 0; } }
@media (min-width: 901px) {
  html.mc-split #mc-resize { display: block; position: fixed; z-index: 1001; top: 0; bottom: 0;
    right: calc(var(--mc-dw) - 14px); width: 14px; cursor: col-resize; touch-action: none; outline: none; }
}
#mc-resize::after { content: ""; position: absolute; left: 5px; top: 50%; width: 4px; height: 44px; margin-top: -22px;
  border-radius: 4px; background: var(--mc-muted); opacity: .5; transition: opacity .15s, background .15s; }
#mc-resize:hover::after, #mc-resize:focus-visible::after, html.mc-dragging #mc-resize::after {
  opacity: 1; background: var(--mc-accent); }
html.mc-dragging, html.mc-dragging * { cursor: col-resize !important; user-select: none !important; }
/* On the direct *.hf.space URL, HF's floating Space badge sits over the drawer's Close button. */
html.mc-split #huggingface-space-header { display: none !important; }
</style>
<script>
(() => {
  const patch = (a, b) => {
    if (a.nodeType !== 1) {
      if (a.nodeValue !== b.nodeValue) a.nodeValue = b.nodeValue;
      return;
    }
    for (const { name } of [...a.attributes]) if (!b.hasAttribute(name)) a.removeAttribute(name);
    for (const { name, value } of [...b.attributes]) if (a.getAttribute(name) !== value) a.setAttribute(name, value);
    sync(a, b);
  };
  const keyOf = (n) => (n.nodeType === 1 && n.getAttribute("data-key")) || null;
  const sync = (parent, next) => {
    const old = [...parent.childNodes];
    const keyed = new Map(old.filter(keyOf).map((n) => [keyOf(n), n]));
    const plain = old.filter((n) => !keyOf(n));
    const wanted = [...next.childNodes];
    wanted.forEach((n, i) => {
      const key = keyOf(n);
      let cur = key ? keyed.get(key) : plain.shift();
      if (key) keyed.delete(key);
      if (cur && cur.nodeType === n.nodeType && cur.nodeName === n.nodeName) patch(cur, n);
      else {
        if (cur) cur.remove();
        cur = n.cloneNode(true);
      }
      if (parent.childNodes[i] !== cur) parent.insertBefore(cur, parent.childNodes[i] || null);
    });
    while (parent.childNodes.length > wanted.length) parent.lastChild.remove();
  };
  const last = {};
  setInterval(() => {
    for (const name of ["jobs", "stats"]) {
      const src = document.querySelector(`#mc-${name}-src .prose`) || document.querySelector(`#mc-${name}-src`);
      const view = document.getElementById(`mc-${name}-view`);
      if (!src || !view) continue;
      const html = src.innerHTML;
      if (html === last[name] && view.dataset.synced === "1") continue;
      const next = document.createElement("div");
      next.innerHTML = html;
      sync(view, next);
      if (view.dataset.synced !== "1") view.dataset.synced = "1";
      last[name] = html;
    }
  }, 250);
  const setValue = (el, value) => {
    const proto = el.tagName === "TEXTAREA" ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
    Object.getOwnPropertyDescriptor(proto, "value").set.call(el, value);
    el.dispatchEvent(new Event("input", { bubbles: true }));
  };
  // 3. The preview drawer. While it is open (`html.mc-split`) the page scrolls in its own fixed
  //    box beside it, so the window itself has nothing to scroll. That matters on huggingface.co:
  //    the app is an iframe that HF (iframe-resizer) makes as tall as the content, so HF's page
  //    scrolls instead of ours, and a fixed drawer would ride along with it and jump back after
  //    every scroll. In split mode the iframe asks for 1px (HF stretches it to fill the window,
  //    so HF's page can't scroll) and Gradio's own size reports are held back until it closes.
  //    The list keeps its place both ways: thin IntersectionObserver stripes tell which part of
  //    the iframe is on screen (it measures against the top window's viewport, even across
  //    origins), and on close HF's page is scrolled back to where the box was.
  const html = document.documentElement;
  const embedded = window.self !== window.top;
  let viewTop = 0;
  const stripes = new Map();
  let layer = null, observer = null;
  const buildStripes = () => {
    if (observer) observer.disconnect();
    if (!layer) {
      layer = document.createElement("div");
      layer.setAttribute("aria-hidden", "true");
      layer.style.cssText = "position:fixed;inset:0;pointer-events:none;opacity:0;z-index:-1;overflow:hidden";
      document.body.appendChild(layer);
    }
    layer.replaceChildren();
    stripes.clear();
    observer = new IntersectionObserver((entries) => {
      for (const e of entries) stripes.set(e.target, e.isIntersecting ? e.intersectionRect : null);
      let top = Infinity;
      for (const r of stripes.values()) if (r) top = Math.min(top, r.top);
      if (top !== Infinity) viewTop = Math.round(top);
    }, { threshold: Array.from({ length: 21 }, (_, i) => i / 20) });
    const step = 40;
    for (let y = 0; y < window.innerHeight; y += step) {
      const s = document.createElement("div");
      s.style.cssText = `position:absolute;left:0;width:1px;top:${y}px;height:${step}px`;
      layer.appendChild(s);
      observer.observe(s);
    }
  };
  const box = () => document.querySelector(".gradio-container");
  const frame = () => (embedded && window.parentIFrame) || null;
  let split = false, keepTop = null, keepUntil = 0;
  const applyTop = () => {  // retried while the iframe shrinks, until the box can scroll that far
    const el = box();
    if (keepTop === null || !el) return;
    el.scrollTop = keepTop;
    if (Math.abs(el.scrollTop - keepTop) < 2 || Date.now() > keepUntil) keepTop = null;
  };
  const openSplit = () => {
    keepTop = embedded ? viewTop : window.scrollY;
    keepUntil = Date.now() + 1500;
    split = true;
    html.classList.add("mc-split");
    applyTop();
    const pf = frame();
    if (pf) {
      if (!pf.mcSize) {
        pf.mcSize = pf.size;
        pf.size = (h, w) => (split ? pf.mcSize(1) : pf.mcSize(h, w));
      }
      pf.mcSize(1);
    }
  };
  const closeSplit = () => {
    const top = box()?.scrollTop || 0;
    split = false;
    keepTop = null;
    html.classList.remove("mc-split");
    const pf = frame();
    if (!pf?.mcSize) return window.scrollTo(0, top);
    pf.mcSize(html.scrollHeight);  // Gradio reports the exact height right after
    if (top <= 0) return;
    // Size reports are throttled, so scroll HF's page only once the iframe has grown back.
    const before = window.innerHeight;
    let timer = 0;
    const scrollBack = () => {
      window.removeEventListener("resize", onGrow);
      clearTimeout(timer);
      pf.scrollToOffset(0, top);
    };
    const onGrow = () => { if (window.innerHeight > before) scrollBack(); };
    window.addEventListener("resize", onGrow);
    timer = setTimeout(scrollBack, 600);
  };
  const watchDrawer = () => {
    const open = !!document.getElementById("mc-preview");
    if (open !== split) (open ? openSplit : closeSplit)();
  };
  // Drag the drawer's left edge to resize it (wide screens); double-click resets.
  const WIDTH_KEY = "mc-drawer-width";
  const setWidth = (px) => {
    if (px) html.style.setProperty("--mc-drawer-w", Math.round(px) + "px");
    else html.style.removeProperty("--mc-drawer-w");
  };
  const fitWidth = (px) => Math.max(600, Math.min(window.innerWidth - 340, px));
  const saveWidth = () => {
    try {
      const px = parseInt(html.style.getPropertyValue("--mc-drawer-w"), 10);
      if (px > 0) localStorage.setItem(WIDTH_KEY, String(px)); else localStorage.removeItem(WIDTH_KEY);
    } catch (e) {}
  };
  try {
    const saved = parseInt(localStorage.getItem(WIDTH_KEY), 10);
    if (saved > 0) setWidth(saved);
  } catch (e) {}
  const buildHandle = () => {
    const handle = document.createElement("div");
    handle.id = "mc-resize";
    handle.tabIndex = 0;
    handle.title = "Drag to resize the preview (double-click to reset)";
    handle.setAttribute("role", "separator");
    handle.setAttribute("aria-orientation", "vertical");
    handle.setAttribute("aria-label", "Resize the preview");
    handle.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      e.preventDefault();
      handle.setPointerCapture(e.pointerId);
      html.classList.add("mc-dragging");
    });
    handle.addEventListener("pointermove", (e) => {
      if (handle.hasPointerCapture(e.pointerId)) setWidth(fitWidth(window.innerWidth - e.clientX));
    });
    handle.addEventListener("lostpointercapture", () => {
      html.classList.remove("mc-dragging");
      saveWidth();
    });
    handle.addEventListener("dblclick", () => { setWidth(0); saveWidth(); });
    handle.addEventListener("keydown", (e) => {
      const step = { ArrowLeft: 40, ArrowRight: -40 }[e.key];
      if (!step) return;
      e.preventDefault();
      const drawer = document.getElementById("mc-preview");
      if (drawer) { setWidth(fitWidth(drawer.getBoundingClientRect().width + step)); saveWidth(); }
    });
    document.body.appendChild(handle);
  };
  let lastHeight = 0;
  const onResize = () => {
    applyTop();
    if (!embedded || Math.abs(window.innerHeight - lastHeight) < 4) return;
    lastHeight = window.innerHeight;
    buildStripes();
  };
  const start = () => {
    buildHandle();
    onResize();
    window.addEventListener("resize", onResize);
    new MutationObserver(watchDrawer).observe(document.body, { childList: true, subtree: true });
    watchDrawer();
  };
  if (document.body) start(); else document.addEventListener("DOMContentLoaded", start);
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") document.querySelector("#mc-preview-close")?.click();
  });
  document.addEventListener("click", (event) => {
    const button = event.target.closest("[data-job-action]");
    if (!button) return;
    event.preventDefault();
    const message = button.getAttribute("data-confirm");
    if (message && !window.confirm(message)) return;
    const box = document.querySelector("#mc-action textarea, #mc-action input");
    const trigger = document.querySelector("#mc-action-go");
    if (!box || !trigger) return;
    if (button.classList.contains("mc-icon-btn")) {
      button.classList.add("mc-spin");
      setTimeout(() => button.classList.remove("mc-spin"), 1500);
    }
    setValue(box, button.getAttribute("data-job-action") + ":" + Date.now());
    setTimeout(() => trigger.click(), 30);
  });
})();
</script>
"""
