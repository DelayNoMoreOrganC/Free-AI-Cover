"""Personal singing cards and reversible version management."""
from html import escape
from pathlib import Path

import gradio as gr
import voice_cards as cards
from cover_analysis import check_samples


def _state(requested=None, selected=None):
    groups, available, pinned = cards.library()
    trash, choices = [], []
    for group in groups:
        key = group["current"]
        if group.get("trash"):
            trash.append(("整张歌声卡 · " + group["name"], "card:" + key))
            continue
        for k, item in group["versions"].items():
            if item.get("trash"):
                trash.append(("单个版本 · " + cards.version_label(group, k), "version:" + k))
        if key in available:
            count = sum(k in available for k in group["versions"])
            default = " · 默认" if key == pinned else ""
            choices.append((f'{group["name"]}\n正在使用 v{group["versions"][key]["number"]} · {count} 个版本{default}', key))
    valid = [k for _, k in choices]
    active = next((k for k in (requested, pinned, *valid) if k in valid), None)
    group = available.get(active)
    versions = []
    if group:
        for key, item in sorted(group["versions"].items(), key=lambda kv: -kv[1]["number"]):
            if key not in available:
                continue
            tag = "当前使用" if key == active else "待试听" if item.get("review") else "历史版本"
            count = len(item.get("sources", []))
            data = f"{count} 段清唱" if count else "未绑定录音"
            epoch = f' · {item["epoch"]} 轮' if type(item.get("epoch")) is int else ""
            versions.append((f'v{item["number"]}   {tag}\n{data}{epoch}', key))
    version = selected if selected in dict((k, n) for n, k in versions) else active
    return choices, active, group, versions, version, trash


def _report(group, selected):
    if not group or not selected:
        return '<div class="vl-empty">还没有歌声卡。上传清唱训练，或从备份恢复已有声音。</div>'
    current = group["current"]
    members = group["versions"]
    item = members[selected]
    number = item["number"]
    baseline = current if selected != current else next((k for k, v in members.items()
                if v["number"] == item.get("parent") and not v.get("trash")), None)
    def line(key):
        r = members[key]
        row = cards.get_model(key)
        if cards.pair(row) != r["hashes"]:
            raise ValueError("版本文件已更改")
        stats = cards.training_range(row)
        hz, duration = "暂无统计", "暂无统计"
        if stats:
            hz = f'{stats["p5_hz"]:.0f} – {stats["p95_hz"]:.0f} Hz'
            m, s = divmod(round(stats["reference_seconds"]), 60)
            duration = f"{m} 分 {s:02d} 秒"
        recordings = f'{len(r["sources"])} 段' if r.get("sources") else "未绑定"
        return f'<div class="vl-grid"><b>v{r["number"]}</b><span>{recordings}</span><span>{duration}</span><span>{hz}</span></div>'
    info = "当前翻唱版本" if selected == current else "切换前可先对比试听"
    difference = ""
    if baseline and members[baseline].get("sources") and item.get("sources"):
        old, new = set(members[baseline]["sources"]), set(item["sources"])
        difference = f'与 v{members[baseline]["number"]} 相比，增加 {len(new-old)} 段，减少 {len(old-new)} 段'
    rows = line(selected)
    if baseline:
        try:
            rows += line(baseline)
        except (OSError, ValueError):
            difference = "对照版本暂不可用"
    return (f'<div class="vl-report"><div class="vl-title"><b>{escape(group["name"])} · v{number}</b>'
            f'<span>{info}</span></div><div class="vl-grid vl-label"><span>版本</span><span>录音</span>'
            f'<span>有效歌声</span><span>常唱音区</span></div>{rows}'
            f'<div class="vl-detail">{difference or "有效歌声按训练中可识别音高的时长估算"}　·　高音稳定性请以试听为准</div></div>')


def library_tab(quick_train, manual_train_tab):
    from tabs.cover.cover import _comparison_events
    initial = _state()
    items, active, group, versions, selected, trash = initial
    queue = dict(concurrency_id="training-workflow", concurrency_limit=1, api_name=False)
    simple = dict(queue=False, api_name=False, show_progress="hidden")
    with gr.Column(elem_classes="applio-card", elem_id="voice-library"):
        gallery = gr.Radio(label="我的歌声卡片", choices=items, value=active, interactive=True,
                           elem_classes="voice-cards", visible=bool(items))
        with gr.Row(elem_id="vl-actions"):
            use = gr.Button("用于翻唱", variant="primary", interactive=bool(active), elem_id="vl-use")
            upgrade = gr.Button("＋ 补录升级", interactive=bool(active))
            create = gr.Button("新建声线")
            refresh = gr.Button("刷新", min_width=70, scale=0)
        with gr.Column(visible=bool(active), min_width=0) as management:
            version = gr.Radio(label="版本记录", choices=versions, value=selected, interactive=True,
                               elem_classes="voice-cards", elem_id="vl-versions")
            report = gr.HTML(_report(group, selected))
            with gr.Row(elem_id="vl-controls"):
                switch = gr.Button("设为当前版本", interactive=False)
                compare = gr.Button("对比试听", interactive=len(versions)>1)
                remove = gr.Button("删除此版本", interactive=False)
            gr.Markdown("选中历史版本后可切换或删除。当前版本受到保护。", elem_id="vl-tip")
        notice = gr.Markdown("")
        pending = gr.State(None)
        with gr.Column(visible=False, min_width=0, elem_id="vl-confirm") as confirm:
            question = gr.Markdown()
            with gr.Row():
                yes = gr.Button("确认")
                no = gr.Button("取消")
    with gr.Column(visible=not bool(active), elem_classes="applio-card", min_width=0, elem_id="vl-training") as training:
        training_target = gr.State(None)
        heading = gr.Markdown("### 新建声线")
        name = gr.Textbox(label="给声线取名", placeholder="例如 晴天清唱")
        samples = gr.File(label="上传自己的清唱录音（可以多选）", file_count="multiple", file_types=["audio"], type="filepath")
        qc = gr.Markdown(check_samples([])[0], elem_id="recording-check")
        def inspect_recordings(files):
            return check_samples(files)[0]
        samples.change(inspect_recordings, samples, qc, trigger_mode="always_last",
                       concurrency_limit=1, api_name="check_singing_samples")
        test_song = gr.File(label="训练后自动对比的歌曲（可选）", file_types=["audio"], type="filepath", visible=False)
        consent = gr.Checkbox(label="我有权使用这些录音，并同意使用条款", value=False,
                              info="[阅读使用条款](https://github.com/IAHispano/Applio/blob/main/TERMS_OF_USE.md)")
        with gr.Row():
            start = gr.Button("一键训练新声线", variant="primary")
            close = gr.Button("收起")
        progress = gr.Markdown()
    with gr.Column(visible=False, elem_classes="applio-card", min_width=0, elem_id="vl-listen") as auditions:
        pair_text = gr.Markdown()
        song = gr.File(label="上传同一首歌，自动对比 30 秒", file_types=["audio"], type="filepath")
        with gr.Row():
            offset = gr.Textbox(label="试听起点", placeholder="自动找高音段，也可填 1:06")
            listen = gr.Button("生成两版试听", variant="primary")
        listen_status = gr.Markdown()
        with gr.Row():
            player_a = gr.Audio(type="filepath", label="A · 当前版本", interactive=False)
            player_b = gr.Audio(type="filepath", label="B · 对照版本", interactive=False)
        hide_players = gr.Button("收起试听")
    with gr.Accordion("回收站与整卡管理", open=False, elem_id="vl-trash"):
        gr.Markdown("移入回收站后，翻唱页会隐藏相应声音。模型、清唱和历史作品保留在本机，不会自动清空。")
        with gr.Row():
            bin_pick = gr.Dropdown(label="回收站", choices=trash, value=trash[0][1] if trash else None,
                                   interactive=True, filterable=False)
            recover = gr.Button("恢复所选内容", interactive=bool(trash))
        remove_card = gr.Button("删除整张歌声卡", interactive=bool(active))
    with gr.Accordion("声线备份与迁移", open=False):
        gr.Markdown("只导出所选版本的模型、索引、音区和演唱参数，不含录音或历史作品。声线包可以复刻你的声音，请私下保管。")
        with gr.Row():
            backup = gr.Button("生成所选版本的备份", interactive=bool(active))
            download = gr.DownloadButton("下载声线包", visible=False)
        with gr.Row():
            archive = gr.File(label="从可信的本机备份导入", type="filepath", file_types=[".zip"])
            restore_name = gr.Textbox(label="新卡片名称")
        restore_zip = gr.Button("导入为新卡")
    outputs = [gallery, version, report, use, upgrade, management, switch, compare, remove,
               bin_pick, recover, remove_card, backup, download, confirm, pending, notice, auditions, training]

    def refresh_cards(key=None, pick=None, message=""):
        items, active, group, versions, selected, trash = _state(key, pick)
        enabled = gr.update(interactive=bool(active))
        different = gr.update(interactive=bool(active and selected != active))
        return [gr.update(choices=items, value=active, visible=bool(items)),
                gr.update(choices=versions, value=selected), _report(group, selected), enabled,
                gr.update(interactive=bool(active and group["versions"][active].get("sources"))),
                gr.update(visible=bool(active)), different, gr.update(interactive=len(versions)>1), different,
                gr.update(choices=trash, value=trash[0][1] if trash else None), gr.update(interactive=bool(trash)),
                enabled, enabled, gr.update(value=None, visible=False), gr.update(visible=False), None, message,
                gr.update(visible=False), gr.update(visible=not bool(active))]

    def sync(event):
        event.then(refresh_cards, gallery, outputs, **simple)
    refresh.click(refresh_cards, gallery, outputs, **simple)
    gallery.input(refresh_cards, gallery, outputs, **simple)
    version.input(refresh_cards, [gallery, version], outputs, **simple)

    def ask(key, pick, action):
        g = cards.require_version(key)
        if g["current"] != key or pick not in g["versions"]:
            raise gr.Error("版本已更改，请刷新。")
        label = cards.version_label(g, pick)
        if action == "switch":
            msg = f"以后用 **{label}** 翻唱？可以随时切回。"
        elif action == "remove":
            if key == pick:
                raise gr.Error("请先切换当前版本。")
            msg = f"将 **{label}** 移入回收站？其他版本不受影响。"
        else:
            msg = f"将 **{g['name']}** 整张卡及所有版本移入回收站？已有作品仍可播放。"
        return gr.update(visible=True), msg, (key, pick, action), gr.update(value="确认切换" if action=="switch" else "移入回收站")

    def bind(button, action):
        button.click(lambda a,b: ask(a,b,action), [gallery, version], [confirm, question, pending, yes], **simple).then(None, js="() => requestAnimationFrame(() => document.getElementById('vl-confirm')?.scrollIntoView({block:'nearest'}))", **simple)
    bind(switch, "switch")
    bind(remove, "remove")
    bind(remove_card, "remove_card")
    no.click(lambda: (gr.update(visible=False), None), outputs=[confirm, pending], **simple)

    def commit(request, key, pick):
        if not request or list(request[:2]) != [key, pick]:
            raise gr.Error("选择已变化，请重新确认。")
        try:
            target = cards.change_version(*request)
            return refresh_cards(target, message="已切换当前版本。" if request[2]=="switch" else "已移入回收站，可以随时恢复。")
        except (OSError, ValueError) as e:
            raise gr.Error(str(e)) from e
    yes.click(commit, [pending, gallery, version], outputs, **queue)

    def recover_item(token):
        try:
            kind, _, key = (token or "").partition(":")
            g = cards.group_for(cards.library()[0], key)
            if not g:
                raise ValueError("请选择回收站中的项目。")
            target = cards.change_version(g["current"], key, "restore_card" if kind=="card" else "restore")
            return refresh_cards(target, key, "已恢复，其他版本保持不变。")
        except (OSError, ValueError) as e:
            raise gr.Error(str(e)) from e
    recover.click(recover_item, bin_pick, outputs, **queue)

    def open_form(parent=None):
        label, button = "### 新建声线", "一键训练新声线"
        if parent:
            g = cards.require_version(parent)
            number = max(v["number"] for v in g["versions"].values())+1
            count = len(g["versions"][parent].get("sources", []))
            label = (f"### {cards.version_label(g,parent)} → v{number}\n\n沿用 {count} 段清唱，只需上传新增录音。"
                     "合并体检后独立训练 200 轮，不会替换当前版本。")
            button = f"开始训练 v{number}"
        return (gr.update(visible=True), parent, label, gr.update(value="", visible=not parent),
                gr.update(value=button), None, False, "", gr.update(visible=False), None, gr.update(visible=False),
                gr.update(visible=bool(parent), value=None))
    form_out = [training, training_target, heading, name, start, samples, consent, progress, confirm, pending, auditions, test_song]
    def reveal(event, panel):
        event.then(None, js="() => requestAnimationFrame(() => document.getElementById('"+panel+"')?.scrollIntoView({block:'nearest', behavior:'smooth'}))", **simple)
    reveal(upgrade.click(open_form, gallery, form_out, **simple), "vl-training")
    reveal(create.click(lambda:open_form(), outputs=form_out, **simple), "vl-training")
    close.click(lambda: gr.update(visible=False), outputs=training, **simple)

    train_out = [*outputs, progress, samples, consent, training_target, name, test_song, pair_text,
                 player_a, player_b, listen_status, song, offset]
    def train(label, files, accepted, parent, trial):
        def update(values):
            return [values.get(component, gr.skip()) for component in train_out]
        try:
            for text, key in quick_train(label, files, accepted, parent):
                if not isinstance(key, str):
                    yield update({progress:text})
                    continue
                g = cards.require_version(key)
                changes = dict(zip(outputs, refresh_cards(g["current"], key, text)))
                changes.update({progress:"", samples:None, consent:False, training_target:None, name:"", test_song:None})
                if trial and parent:
                    changes.update({auditions:gr.update(visible=True),
                        pair_text:f"### A　{cards.version_label(g,parent)}　与　B　{cards.version_label(g,key)}",
                        player_a:None, player_b:None, listen_status:"正在准备对比试听…", song:trial, offset:""})
                yield update(changes)
                if trial and parent:
                    for status, left, right in audition(parent, key, trial, ""):
                        yield update({listen_status:status, player_a:left, player_b:right})
        except (ValueError, OSError) as e:
            raise gr.Error(str(e)) from e
    start.click(train, [name, samples, consent, training_target, test_song], train_out, **queue)

    def compare_form(active, selected):
        g = cards.require_version(active)
        if selected == active:
            selected = next((v for _,v in _state(active)[3] if v != active), None)
        if not selected or selected not in g["versions"]:
            raise gr.Error("没有可供对比的其他版本。")
        return [*refresh_cards(active, selected)[:-2], gr.update(visible=True), gr.update(visible=False),
                f"### A　{cards.version_label(g,active)}　与　B　{cards.version_label(g,selected)}", None, None, ""]
    reveal(compare.click(compare_form, [gallery, version], [*outputs, pair_text, player_a, player_b, listen_status], **simple), "vl-listen")
    def audition(active, selected, path, start):
        g = cards.require_version(active)
        if active != g["current"] or selected not in g["versions"] or active == selected:
            raise gr.Error("请重新选择对照版本。")
        yield "正在分析歌曲…", None, None
        for event in _comparison_events(path, "smart", False, active, False, start, other=selected, smart=True):
            yield (event["status"], gr.update(value=event["left_audio"], label=event["left_label"]) if "left_audio" in event else gr.skip(),
                   gr.update(value=event["right_audio"], label=event["right_label"]) if "right_audio" in event else gr.skip())
    listen.click(audition, [gallery, version, song, offset], [listen_status, player_a, player_b], **queue)
    hide_players.click(lambda: gr.update(visible=False), outputs=auditions, **simple)

    def make_backup(key):
        try:
            return gr.update(value=cards.export_voice(key), visible=True)
        except (OSError, ValueError) as e:
            raise gr.Error(str(e)) from e
    backup.click(make_backup, version, download, **queue)
    def load_backup(label, file):
        try:
            key = cards.import_voice(label, file)
            return [*refresh_cards(key, message="已导入为新卡，默认声音未更改。"), None, ""]
        except (OSError, ValueError) as e:
            raise gr.Error(str(e)) from e
    restore_zip.click(load_backup, [restore_name, archive], [*outputs, archive, restore_name], **queue)
    with gr.Accordion("手动训练、继续训练与模型导出", open=False):
        trained, indexed = manual_train_tab()
    for event in (trained, indexed):
        sync(event)
    return refresh_cards, gallery, use, sync
