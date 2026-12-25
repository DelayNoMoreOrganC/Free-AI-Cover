"""Gradio adaptation of the Desktop sidebar, workspace and design tokens.

Reference: frontend/web/components/layout/{Sidebar,nav} and app/globals.css.
The engine's existing page builders remain mounted when navigating.
"""

import base64
from contextlib import contextmanager, nullcontext
from functools import partial
import html
import json
from pathlib import Path
from urllib.parse import quote

import gradio as gr

from assets.app_links import ECOSYSTEM, guide_url

_ROOT = Path(__file__).resolve().parent / "ui"

MAIN_SECTIONS = ("翻唱", "声线")
SECTIONS = (
    (MAIN_SECTIONS[0], (("cover", "一键翻唱"),)),
    (MAIN_SECTIONS[1], (("training", "我的声线"),)),
    ("模型与调试", (("inference", "模型调试"), ("models", "模型管理"), ("tensorboard", "训练监控"), ("audio", "音频工具"))),
    ("设置与问题排查", (("settings", "设置"), ("terminal", "运行日志"), ("report", "报告错误"))),
)

# A short, always-visible purpose under each button, and instructions on the page.
HINTS = {
    "cover": "上传歌曲，自动合回伴奏",
    "inference": "用短录音试听和调整换声效果",
    "models": "导入或下载新的声音",
    "training": "训练、升级和管理版本",
    "tensorboard": "查看训练进度和曲线",
    "audio": "查看音高或检查模型信息",
    "terminal": "查看任务进度与报错原因",
    "settings": "更改界面和运行偏好",
    "report": "查看系统信息并反馈问题",
}

DESCRIPTIONS = {
    "cover": "上传原曲，选一张声线卡。系统会自动分离人声、匹配音区，再合回原伴奏。",
    "inference": "用一段清晰的单人录音测试不同模型。这里的调整只用于试音，不会改变「AI 翻唱」的默认声音。",
    "models": "在这里导入或下载声线模型。已有自己的声线时，直接进入「AI 翻唱」即可。",
    "training": "补录后先试听，满意再切换。已有作品不会改变。",
    "tensorboard": "使用 TensorBoard 查看训练曲线，了解模型在训练过程中的变化。",
    "audio": "选择需要的工具，检查声线模型或查看一段音频的音高变化。",
    "terminal": "任务没有完成时，在这里查看最新进度和错误提示。",
    "settings": "在这里调整界面和运行偏好。第一次使用可以保留默认设置。",
    "report": "遇到问题时，先查看系统信息，再说明当时的操作和错误提示。",
}

# Exact SVG nodes from the app's lucide-react 1.47.0 package (ISC).
# Shared entries follow frontend/web/components/layout/nav.ts; Terminal is also
# used by TrainingConsole.tsx. See ui/LUCIDE-LICENSE.md for attribution.
_ICONS = json.loads((_ROOT / "icons.json").read_text(encoding="utf-8"))
_ICONS["cover"] = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="black" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 18V5l12-3v13M9 9l12-3"/><ellipse cx="6" cy="18" rx="3" ry="3"/><ellipse cx="18" cy="15" rx="3" ry="3"/></svg>'


def stylesheet():
    css = (_ROOT / "shell.css").read_text(encoding="utf-8")
    font = _ROOT / "Syne-Variable.ttf"
    if font.is_file():
        data = base64.b64encode(font.read_bytes()).decode("ascii")
        css += '\n@font-face{font-family:"Applio Syne";font-style:normal;font-weight:400 800;font-display:swap;src:url(data:font/ttf;base64,' + data + ') format("truetype");}'
    for key, svg in _ICONS.items():
        css += f'\n.applio-nav-{key}::before,.applio-link-{key}::before{{mask-image:url("data:image/svg+xml,{quote(svg)}");}}'
    for key, hint in HINTS.items():
        css += f'\n.applio-nav-{key}::after{{content:{json.dumps(hint, ensure_ascii=False)};}}'
    return css


def create_theme():
    return gr.themes.Base(
        primary_hue="neutral",
        secondary_hue="neutral",
        neutral_hue="neutral",
        font=[gr.themes.Font(name) for name in ("Applio Syne", "Segoe UI", "sans-serif")],
        font_mono=[gr.themes.Font(name) for name in ("Consolas", "monospace")],
    )


def _link(label, url, icon=None):
    classes = f' class="applio-footer-link applio-link-{icon}"' if icon else ""
    return f'<a{classes} href="{html.escape(url, quote=True)}" target="_blank" rel="noopener noreferrer">{html.escape(label)}</a>'


def page_header(key, title, translate):
    if key == "cover":
        title = "用自己的声音唱一首歌"
    guide = ECOSYSTEM["guides"].get(key)
    help_link = _link("使用指南 ↗", guide_url(key)) if guide else ""
    gr.HTML(
        '<header class="applio-page-heading">'
        f'<div><h1>{html.escape(translate(title))}</h1>'
        f'<p>{html.escape(translate(DESCRIPTIONS[key]))}</p></div>{help_link}</header>',
        elem_classes="applio-page-header",
    )


def step_header(number, title, translate=lambda text: text, description=None):
    desc = (
        f'<p class="applio-card-desc">{html.escape(translate(description))}</p>'
        if description
        else ""
    )
    gr.HTML(
        '<div class="applio-card-head">'
        '<h2 class="applio-card-heading">'
        f'<span class="applio-step">{number}</span>{html.escape(translate(title))}</h2>'
        f"{desc}</div>",
        elem_classes="applio-step-header",
    )


@contextmanager
def step_card(number, title, translate=lambda text: text, description=None):
    with gr.Column(scale=0, min_width=0, elem_classes="applio-card"):
        step_header(number, title, translate, description)
        yield


def build_workspace(builders, translate=lambda text: text, app=None):
    """Build persistent Gradio workspaces with app-style sidebar navigation."""
    nav = {}
    card_panels = {}
    terminal_controls = None
    entries = [item for _, items in SECTIONS for item in items]
    with gr.Row(elem_id="applio-shell", equal_height=False):
        with gr.Column(scale=0, min_width=220, elem_id="applio-sidebar"):
            version = json.loads(
                (_ROOT.parent / "config_template.json").read_text(encoding="utf-8")
            )["version"]
            mark = (_ROOT / "studio-mark.svg").read_text(encoding="utf-8").replace(
                "<svg ", '<svg aria-hidden="true" ', 1)
            gr.HTML(f'<div class="applio-brand">{mark}<span>AI 翻唱</span></div>')
            menu = gr.Button("菜单", size="sm", elem_id="applio-menu-toggle")
            menu.click(
                fn=None,
                js="""() => {
                    const sidebar = document.getElementById('applio-sidebar');
                    const open = sidebar.classList.toggle('mobile-open');
                    const button = document.getElementById('applio-menu-toggle');
                    button.setAttribute('aria-expanded', String(open));
                    button.setAttribute('aria-controls', 'applio-navigation');
                }""",
                queue=False,
            )
            with gr.Column(elem_id="applio-navigation"):
                for section, items in SECTIONS:
                    panel = (nullcontext() if section in MAIN_SECTIONS else
                             gr.Accordion(section, open=False, elem_classes="nav-disclosure"))
                    with panel, gr.Column(scale=0, min_width=0, elem_classes="applio-nav-group"):
                        if section in MAIN_SECTIONS:
                            gr.HTML(
                                f'<h2>{html.escape(translate(section))}</h2>',
                                elem_classes="applio-nav-heading",
                            )
                        for key, label in items:
                            nav[key] = gr.Button(
                                translate(label),
                                variant="primary" if key == "cover" else "secondary",
                                elem_classes=["applio-nav-item", f"applio-nav-{key}"],
                            )
            links = ECOSYSTEM["links"]
            gr.HTML(
                '<details class="applio-sidebar-footer"><summary>关于与帮助</summary>'
                + f'<span class="studio-engine">Applio v{html.escape(str(version))}</span>'
                + '<div class="applio-sidebar-resources">'
                + _link("项目官网", links["website"], "website")
                + _link("使用文档", links["docs"], "docs")
                + '</div>'
                + _link("Discord 社区", links["discord"], "community")
                + '<div class="applio-sidebar-support">'
                + _link("支持项目", links["support"], "support")
                + '<span aria-hidden="true">·</span>'
                + _link(translate("Patreon"), links["patreon"])
                + '</div>'
                + '</details>'
            )

        with gr.Column(elem_id="applio-content", min_width=0):
            with gr.Tabs(selected="cover", elem_id="applio-pages") as pages:
                for key, title in entries:
                    with gr.Tab(title, id=key, elem_id=f"applio-page-{key}", elem_classes="applio-page"):
                        page_header(key, title, translate)
                        controls = builders[key]()
                        if key == "terminal":
                            terminal_controls = controls
                        if key in ("training", "cover"):
                            card_panels[key] = controls
            gr.HTML(
                '<footer class="applio-footer">'
                + _link(translate("Terms of use"), "https://github.com/IAHispano/Applio/blob/main/TERMS_OF_USE.md")
                + '</footer>'
            )

    terminal_timer, terminal_live = terminal_controls or (None, None)

    def navigate(key, live_updates=True):
        updates = [gr.Tabs(selected=key)] + [
            gr.Button(variant="primary" if item == key else "secondary") for item in nav
        ]
        if terminal_timer is not None:
            updates.append(gr.Timer(active=key == "terminal" and live_updates))
        return updates

    def bind_navigation(button, key, after=None):
        event = (after.success if after is not None else button.click)(
            partial(navigate, key),
            inputs=[terminal_live] if terminal_live is not None else None,
            outputs=[pages, *nav.values(), *([terminal_timer] if terminal_timer is not None else [])],
            queue=False, show_progress="hidden",
        )
        if key in card_panels:
            sync, card, *extras = card_panels[key]
            if key == "training":
                extras[-1](event)
            else:
                event.then(sync, inputs=card, outputs=card,
                           queue=False, show_progress="hidden", api_name=False).then(
                    extras[1], inputs=card, outputs=extras[2], queue=False, show_progress="hidden", api_name=False)
        event.then(
            fn=None,
            js="""() => requestAnimationFrame(() => requestAnimationFrame(() => {
                window.dispatchEvent(new Event('resize'));
                const page = [...document.querySelectorAll('#applio-pages > [role="tabpanel"]')]
                    .find(node => node.getBoundingClientRect().width > 0);
                const heading = page?.querySelector('h1');
                if (heading) { heading.tabIndex = -1; heading.focus({preventScroll: true}); }
                document.getElementById('applio-sidebar')?.classList.remove('mobile-open');
                document.getElementById('applio-menu-toggle')?.setAttribute('aria-expanded', 'false');
                document.querySelectorAll('#applio-navigation button').forEach(button => {
                    if (button.classList.contains('primary')) button.setAttribute('aria-current', 'page');
                    else button.removeAttribute('aria-current');
                });
                window.scrollTo({top: 0, behavior: 'instant'});
            }))""",
            queue=False,
        )

    for key, button in nav.items():
        bind_navigation(button, key)
    _, gallery, use, refresh_library = card_panels["training"]
    sync_cover, cover_voice, new_card, sync_other, other_voice = card_panels["cover"]
    bind_navigation(new_card, "training")
    if app is not None:
        handle = app.load(lambda: sync_cover(None), outputs=cover_voice, queue=False, show_progress="hidden", api_name=False)
        refresh_library(handle)
        handle.then(sync_other, inputs=cover_voice, outputs=other_voice, queue=False, show_progress="hidden", api_name=False)
    def apply_card(selected):
        if not selected:
            raise gr.Error("请先选择一张歌声卡。")
        update = sync_cover(selected)
        if update["value"] != selected:
            raise gr.Error("这张声线卡已不可用，请刷新卡片。")
        return update
    selected = use.click(apply_card, gallery, cover_voice, queue=False, api_name=False)
    bind_navigation(use, "cover", after=selected)
    return pages
