import os
from pathlib import Path
import re
import shutil
import sys
import zipfile
from multiprocessing import cpu_count

import gradio as gr

from assets.i18n.i18n import I18nAuto
from assets.app_shell import step_card
from core import (
    run_extract_script,
    run_index_script,
    run_preprocess_script,
    run_prerequisites_script,
    run_train_script,
)
from rvc.configs.config import get_gpu_info, get_number_of_gpus, max_vram_gpu
from rvc.lib.utils import format_title
from tabs.settings.sections.restart import stop_train

i18n = I18nAuto()
now_dir = os.getcwd()
sys.path.append(now_dir)


sup_audioext = {
    "wav",
    "mp3",
    "flac",
    "ogg",
    "opus",
    "m4a",
    "mp4",
    "aac",
    "alac",
    "wma",
    "aiff",
    "webm",
    "ac3",
}

# Custom Pretraineds
pretraineds_custom_path = os.path.join(
    now_dir, "rvc", "models", "pretraineds", "custom"
)

pretraineds_custom_path_relative = os.path.relpath(pretraineds_custom_path, now_dir)

custom_embedder_root = os.path.join(
    now_dir, "rvc", "models", "embedders", "embedders_custom"
)
custom_embedder_root_relative = os.path.relpath(custom_embedder_root, now_dir)

os.makedirs(custom_embedder_root, exist_ok=True)
os.makedirs(pretraineds_custom_path_relative, exist_ok=True)


def get_pretrained_list(suffix):
    return [
        os.path.join(dirpath, filename)
        for dirpath, _, filenames in os.walk(pretraineds_custom_path_relative)
        for filename in filenames
        if filename.endswith(".pth") and suffix in filename
    ]


pretraineds_list_d = get_pretrained_list("D")
pretraineds_list_g = get_pretrained_list("G")


def refresh_custom_pretraineds():
    return (
        {
            "choices": path_choices(sorted(get_pretrained_list("G"))),
            "__type__": "update",
        },
        {
            "choices": path_choices(sorted(get_pretrained_list("D"))),
            "__type__": "update",
        },
    )


# Dataset Creator
datasets_path = os.path.join(now_dir, "assets", "datasets")

if not os.path.exists(datasets_path):
    os.makedirs(datasets_path)

datasets_path_relative = os.path.relpath(datasets_path, now_dir)


def get_datasets_list():
    return [
        dirpath
        for dirpath, _, filenames in os.walk(datasets_path_relative)
        if any(filename.endswith(tuple(sup_audioext)) for filename in filenames)
    ]


def refresh_datasets():
    return {"choices": path_choices(sorted(get_datasets_list())), "__type__": "update"}


# Model Names
models_path = os.path.join(now_dir, "logs")


def get_models_list():
    return [
        os.path.basename(dirpath)
        for dirpath in os.listdir(models_path)
        if os.path.isdir(os.path.join(models_path, dirpath))
        and all(excluded not in dirpath for excluded in ["zips", "mute", "reference"])
    ]


def refresh_models():
    return {"choices": sorted(get_models_list()), "__type__": "update"}


# Refresh Models and Datasets
def refresh_models_and_datasets():
    return (
        {"choices": sorted(get_models_list()), "__type__": "update"},
        {"choices": path_choices(sorted(get_datasets_list())), "__type__": "update"},
    )


def display_name(path):
    """Dropdown label for a path: the file or folder name, without extension."""
    return os.path.splitext(os.path.basename(path))[0]


def path_choices(paths):
    """
    Convert a list of paths into (label, value) dropdown choices so only the
    file name is displayed and announced instead of the full relative path.
    The order of `paths` is preserved, and duplicate names are disambiguated
    by appending the parent folder name.
    """
    names = [display_name(path) for path in paths]
    counts = {}
    for name in names:
        counts[name] = counts.get(name, 0) + 1
    choices = []
    for name, path in zip(names, paths):
        if counts[name] > 1:
            name = f"{name} ({os.path.basename(os.path.dirname(path))})"
        choices.append((name, path))
    return choices


# Refresh Custom Embedders
def get_embedder_custom_list():
    return [
        os.path.join(dirpath, dirname)
        for dirpath, dirnames, _ in os.walk(custom_embedder_root_relative)
        for dirname in dirnames
    ]


def refresh_custom_embedder_list():
    return {"choices": sorted(get_embedder_custom_list()), "__type__": "update"}


# Drop Model
def save_drop_model(dropbox):
    if ".pth" not in dropbox:
        gr.Info(
            i18n(
                "The file you dropped is not a valid pretrained file. Please try again."
            )
        )
    else:
        file_name = os.path.basename(dropbox)
        pretrained_path = os.path.join(pretraineds_custom_path_relative, file_name)
        if os.path.exists(pretrained_path):
            os.remove(pretrained_path)
        shutil.copy(dropbox, pretrained_path)
        gr.Info(
            i18n(
                "Click the refresh button to see the pretrained file in the dropdown menu."
            )
        )
    return None


# Drop Dataset
def save_drop_dataset_audio(dropbox, dataset_name):
    if not dataset_name:
        gr.Info(i18n("Please enter a valid dataset name. Please try again."))
        return None, None
    else:
        file_extension = os.path.splitext(dropbox)[1][1:].lower()
        if file_extension not in sup_audioext:
            gr.Info(
                i18n(
                    "The file you dropped is not a valid audio file. Please try again."
                )
            )
        else:
            dataset_name = format_title(dataset_name)
            audio_file = format_title(os.path.basename(dropbox))
            dataset_path = os.path.join(now_dir, "assets", "datasets", dataset_name)
            if not os.path.exists(dataset_path):
                os.makedirs(dataset_path)
            destination_path = os.path.join(dataset_path, audio_file)
            if os.path.exists(destination_path):
                os.remove(destination_path)
            shutil.copy(dropbox, destination_path)
            gr.Info(
                i18n(
                    "The audio file has been successfully added to the dataset. Please click the preprocess button."
                )
            )
            dataset_path = os.path.dirname(destination_path)
            relative_dataset_path = os.path.relpath(dataset_path, now_dir)

            return None, relative_dataset_path


# Drop Custom Embedder
def create_folder_and_move_files(folder_name, bin_file, config_file):
    if not folder_name:
        return "Folder name must not be empty."

    folder_name = os.path.basename(folder_name)
    target_folder = os.path.join(custom_embedder_root, folder_name)

    normalized_target_folder = os.path.abspath(target_folder)
    normalized_custom_embedder_root = os.path.abspath(custom_embedder_root)

    if not normalized_target_folder.startswith(normalized_custom_embedder_root):
        return "Invalid folder name. Folder must be within the custom embedder root directory."

    os.makedirs(target_folder, exist_ok=True)

    if bin_file:
        shutil.copy(bin_file, os.path.join(target_folder, os.path.basename(bin_file)))
    if config_file:
        shutil.copy(
            config_file, os.path.join(target_folder, os.path.basename(config_file))
        )

    return f"Files moved to folder {target_folder}"


def refresh_embedders_folders():
    custom_embedders = [
        os.path.join(dirpath, dirname)
        for dirpath, dirnames, _ in os.walk(custom_embedder_root_relative)
        for dirname in dirnames
    ]
    return custom_embedders


# Export
def get_pth_list():
    """Export the newest inference weight per experiment, never G/D checkpoints."""
    from voice_catalog import _valid_model
    newest = {}
    for path in Path(models_path).rglob("*.pth"):
        try:
            path = _valid_model(path)
        except (OSError, ValueError):
            continue
        match = re.fullmatch(r"(.+)_(\d+)e(?:_\d+s)?", path.stem)
        key = (path.parent, match.group(1) if match else path.stem)
        score = (int(match.group(2)) if match else 0, path.stat().st_mtime_ns)
        if key not in newest or score > newest[key][0]:
            newest[key] = (score, path)
    return [os.path.relpath(path, now_dir) for _, path in sorted(newest.values(), key=lambda item: str(item[1]))]


def get_index_list():
    return [
        os.path.relpath(os.path.join(dirpath, filename), now_dir)
        for dirpath, _, filenames in os.walk(models_path)
        for filename in filenames
        if filename.endswith(".index") and "trained" not in filename
    ]


def refresh_pth_and_index_list():
    return (
        {"choices": path_choices(sorted(get_pth_list())), "__type__": "update"},
        {"choices": path_choices(sorted(get_index_list())), "__type__": "update"},
    )


# Export Pth and Index Files
def export_pth(pth_path):
    allowed_paths = get_pth_list()
    normalized_allowed_paths = [
        os.path.abspath(os.path.join(now_dir, p)) for p in allowed_paths
    ]
    normalized_pth_path = os.path.abspath(os.path.join(now_dir, pth_path))

    if normalized_pth_path in normalized_allowed_paths:
        return pth_path
    else:
        print(f"Attempted to export invalid pth path: {pth_path}")
        return None


def export_index(index_path):
    allowed_paths = get_index_list()
    normalized_allowed_paths = [
        os.path.abspath(os.path.join(now_dir, p)) for p in allowed_paths
    ]
    normalized_index_path = os.path.abspath(os.path.join(now_dir, index_path))

    if normalized_index_path in normalized_allowed_paths:
        return index_path
    else:
        print(f"Attempted to export invalid index path: {index_path}")
        return None


# Upload to Google Drive
def upload_to_google_drive(pth_path, index_path, model_name):
    if not os.path.exists(os.path.join(models_path, model_name)):
        return gr.Info(i18n("Model folder not found."))
    if not pth_path or not os.path.exists(pth_path):
        return gr.Info(i18n(".pth not found."))
    try:
        zip_path = f"{model_name}.zip"
        gr.Info(i18n("Uploading..."))
        with zipfile.ZipFile(zip_path, "w") as zipf:
            zipf.write(pth_path, os.path.basename(pth_path))
            if index_path and os.path.exists(index_path):
                zipf.write(index_path, os.path.basename(index_path))
        drive_folder = "/content/drive/MyDrive/ApplioExported"
        os.makedirs(drive_folder, exist_ok=True)
        dest = os.path.join(drive_folder, zip_path)
        if os.path.exists(dest):
            os.remove(dest)
        shutil.move(zip_path, dest)
        gr.Info(i18n("Uploaded."))
    except Exception as error:
        print(f"An error occurred uploading to Google Drive: {error}")
        gr.Info(i18n("Upload failed."))


def auto_enable_checkpointing():
    try:
        return max_vram_gpu(0) < 6
    except:
        return False


def _run_training_step(queue_state, stage, operation, args):
    """Block dependent work after a failed step; retrying that step unblocks it."""
    model = str(args[0] or "")
    failed_stage = queue_state.get(model)
    if failed_stage is not None and failed_stage < stage:
        message = i18n("Skipped because a previous step failed.")
        gr.Warning(message)
        return message
    queue_state.pop(model, None)
    try:
        result = operation(*args)
    except Exception:
        queue_state[model] = stage
        raise
    if isinstance(result, str):
        if result.startswith(
            ("Preprocessing failed", "Feature extraction failed", "Training failed", "Index generation failed")
        ):
            queue_state[model] = stage
            gr.Warning(result)
        else:
            gr.Info(result)
    return result


def quick_train(name, files, accepted, parent=None):
    """Create a fresh project only. Existing training and release files are never reused."""
    from voice_cards import upgrade_plan, register_training, list_voice_models, fingerprints
    name = (name or "").strip()
    extra = list(files or [])
    if parent:
        try:
            name, _, original = upgrade_plan(parent)
        except (ValueError, OSError) as error:
            raise gr.Error(str(error)) from error
        if not extra:
            raise gr.Error("请先上传补录的清唱。")
        files = [*original, *extra]
    if not accepted:
        raise gr.Error("请先阅读并确认使用条款和录音授权。")
    if (not re.fullmatch(r"[\w-]{1,40}", name) or name.startswith(("-", "_")) or
            re.fullmatch(r"(?i:con|prn|aux|nul|com\d|lpt\d|mute|reference)", name)):
        raise gr.Error("请用中英文、数字、下划线或短横线取一个新名字，开头用文字或数字。")
    if not files or any(not Path(p).is_file() or Path(p).suffix[1:].lower() not in sup_audioext for p in files):
        raise gr.Error("请上传至少一段可读取的清唱录音。")
    from cover_analysis import check_samples
    yield "正在检查清唱录音…", gr.skip()
    original_hashes = fingerprints(files)
    report, valid = check_samples(files)
    if not valid:
        yield report, gr.skip()
        return
    project = Path(now_dir) / "logs" / name
    data = Path(now_dir) / "assets" / "datasets" / name
    if project.exists() or data.exists():
        raise gr.Error("这个名字已经用过。请换名创建新版本，已有录音和模型不会被覆盖。")
    cores = min(cpu_count(), 6)
    gpu = str(get_number_of_gpus())
    if not gpu or gpu == "-":
        raise gr.Error("快速训练需要可用的显卡。可改用已有声线，或在手动训练中检查设备。")
    data.mkdir(parents=True, exist_ok=False)
    for n, file in enumerate(files):
        shutil.copyfile(file, data / (str(n) + Path(file).suffix.lower()))
    if fingerprints(data.iterdir()) != original_hashes:
        raise gr.Error("复制期间录音发生变化，请检查素材后重试。")
    stages = [
        ("整理录音", run_preprocess_script, (name, str(data), 40000, cores, "Automatic", False, 3.0, 0.3, "post")),
        ("提取音高和声音特征", run_extract_script, (name, "rmvpe", cores, gpu, 40000, "contentvec", None, 2)),
        ("训练并建立索引", run_train_script, (name, 10, True, True, 200, 40000, 4, gpu, True, False, "Auto")),
    ]
    for n, (stage, operation, args) in enumerate(stages, 1):
        yield f"**{n}/3　{stage}…**　请保持工作台运行。", gr.skip()
        result = operation(*args)
        if not isinstance(result, str) or "successfully" not in result.lower():
            yield f"{stage}未完成。请查看「运行日志」，可在手动训练里继续这个项目。", gr.skip()
            return
    rows = [r for r in list_voice_models(True) if r["id"].startswith(name + "/")]
    if not rows:
        yield "未找到完整的模型和索引。请到手动训练检查结果，必要时重新生成索引。", gr.skip()
        return
    key = max(rows, key=lambda r: r.get("epoch") or 0)["id"]
    group = register_training(key, name, list(data.iterdir()), parent)
    version = group["versions"][key]["number"]
    suffix = "当前版本保持不变。请先对比试听，再决定是否切换。" if parent else "选中声线卡即可用于翻唱。"
    yield f"**{group['name']} v{version} 已生成。** {suffix}", key


def train_tab():
    from tabs.train.library_ui import library_tab
    return library_tab(quick_train, manual_train_tab)


def manual_train_tab():
    # Each session keeps its failure state; all sessions share one FIFO resource
    # queue so preprocessing, extraction and training never overlap.
    queue_state = gr.State({})
    queue_options = {"concurrency_id": "training-workflow", "concurrency_limit": 1}

    def _preprocess_with_toast(state, *args):
        def preprocess(*params):
            gr.Info(i18n("Preprocessing dataset..."))
            return run_preprocess_script(*params)

        return _run_training_step(state, 1, preprocess, args)

    def _extract_with_toast(state, *args):
        def extract(*params):
            gr.Info(i18n("Extracting features..."))
            return run_extract_script(*params)

        return _run_training_step(state, 2, extract, args)

    def _index_in_queue(state, *args):
        return _run_training_step(state, 4, run_index_script, args)

    # Model settings section
    with step_card(1, "给新声线取名", description="用新名字区分不同的训练版本。第一次训练可以先保留默认参数。"):
        with gr.Row():
            with gr.Column():
                model_name = gr.Dropdown(
                    label=i18n("Model Name"),
                    info=i18n("Name of the new model."),
                    choices=get_models_list(),
                    value="my-project",
                    interactive=True,
                    allow_custom_value=True,
                )
                architecture = gr.Dropdown(
                    filterable=False,
                    label=i18n("Architecture"),
                    info=i18n(
                        "Choose the model architecture:\n- **RVC (V2)**: Default option, compatible with all clients.\n- **Applio**: Advanced quality with improved vocoders and higher sample rates, Applio-only."
                    ),
                    choices=["RVC", "Applio"],
                    value="RVC",
                    interactive=True,
                    visible=False,
                )
            with gr.Column():
                sampling_rate = gr.Dropdown(
                    filterable=False,
                    label=i18n("Sampling Rate"),
                    info=i18n("The sampling rate of the audio files."),
                    choices=["32000", "40000", "48000"],
                    value="40000",
                    interactive=True,
                )
                vocoder = gr.Dropdown(
                    filterable=False,
                    label=i18n("Vocoder"),
                    info=i18n(
                        "Choose the vocoder for audio synthesis:\n- **HiFi-GAN**: Default option, compatible with all clients.\n- **MRF HiFi-GAN**: Higher fidelity, Applio-only.\n- **RefineGAN**: Superior audio quality, Applio-only."
                    ),
                    choices=["HiFi-GAN", "RefineGAN"],  # "MRF HiFi-GAN", ],
                    value="HiFi-GAN",
                    interactive=True,
                    visible=True,
                )
        with gr.Accordion(
            i18n("Advanced Settings"),
            open=False,
        ):
            with gr.Row():
                with gr.Column():
                    cpu_cores = gr.Slider(
                        1,
                        min(cpu_count(), 32),  # max 32 parallel processes
                        min(cpu_count(), 32),
                        step=1,
                        label=i18n("CPU Cores"),
                        info=i18n(
                            "The number of CPU cores to use in the extraction process. The default setting are your cpu cores, which is recommended for most cases."
                        ),
                        interactive=True,
                    )

                with gr.Column():
                    gpu = gr.Textbox(
                        label=i18n("GPU Number"),
                        info=i18n(
                            "Specify the number of GPUs you wish to utilize for extracting by entering them separated by hyphens (-)."
                        ),
                        placeholder=i18n("0 to âˆž separated by -"),
                        value=str(get_number_of_gpus()),
                        interactive=True,
                    )
                    gr.Textbox(
                        label=i18n("GPU Information"),
                        info=i18n("The GPU information will be displayed here."),
                        value=get_gpu_info(),
                        interactive=False,
                    )
    # Preprocess section
    with step_card(2, "准备录音", description="选择自己的清唱录音，尽量避免伴奏、混响和其他人的声音。先完成预处理再继续。"):
        dataset_path = gr.Dropdown(
            label=i18n("Dataset Path"),
            info=i18n("Path to the dataset folder."),
            # placeholder=i18n("Enter dataset path"),
            choices=path_choices(get_datasets_list()),
            allow_custom_value=True,
            interactive=True,
        )
        dataset_creator = gr.Checkbox(
            label=i18n("Dataset Creator"),
            value=False,
            interactive=True,
            visible=True,
        )
        with gr.Column(visible=False) as dataset_creator_settings:
            with gr.Accordion(i18n("Dataset Creator")):
                dataset_name = gr.Textbox(
                    label=i18n("Dataset Name"),
                    info=i18n("Name of the new dataset."),
                    placeholder=i18n("Enter dataset name"),
                    interactive=True,
                )
                upload_audio_dataset = gr.File(
                    label=i18n("Upload Audio Dataset"),
                    type="filepath",
                    interactive=True,
                )
        refresh = gr.Button(i18n("Refresh models and datasets"))

        with gr.Accordion(i18n("Advanced Settings"), open=False):
            cut_preprocess = gr.Dropdown(
                filterable=False,
                label=i18n("Audio cutting"),
                info=i18n(
                    "Audio file slicing method: Select 'Skip' if the files are already pre-sliced, 'Simple' if excessive silence has already been removed from the files, or 'Automatic' for automatic silence detection and slicing around it."
                ),
                choices=["Skip", "Simple", "Automatic"],
                value="Automatic",
                interactive=True,
            )
            with gr.Row():
                chunk_len = gr.Slider(
                    0.5,
                    5.0,
                    3.0,
                    step=0.1,
                    label=i18n("Chunk length (sec)"),
                    info=i18n("Length of the audio slice for 'Simple' method."),
                    interactive=True,
                )
                overlap_len = gr.Slider(
                    0.0,
                    0.4,
                    0.3,
                    step=0.1,
                    label=i18n("Overlap length (sec)"),
                    info=i18n(
                        "Length of the overlap between slices for 'Simple' method."
                    ),
                    interactive=True,
                )

            with gr.Row():
                process_effects = gr.Checkbox(
                    label=i18n("Noise filter"),
                    info=i18n(
                        "It's recommended to deactivate this option if your dataset has already been processed."
                    ),
                    value=False,
                    interactive=True,
                    visible=True,
                )

                normalization_mode = gr.Dropdown(
                    filterable=False,
                    label=i18n("Normalization mode"),
                    info=i18n(
                        "Audio normalization: Select 'none' if the files are already normalized, 'pre' to normalize the entire input file at once, or 'post' to normalize each slice individually."
                    ),
                    choices=["none", "pre", "post"],
                    value="post",
                    interactive=True,
                    visible=True,
                )

        preprocess_output_info = gr.Textbox(
            label=i18n("Preprocess output"),
            info=i18n("The output information will be displayed here."),
            value="",
            max_lines=8,
            interactive=False,
        )

        with gr.Row():
            preprocess_button = gr.Button(i18n("Preprocess Dataset"), variant="primary")
            preprocess_button.click(
                fn=_preprocess_with_toast,
                inputs=[
                    queue_state,
                    model_name,
                    dataset_path,
                    sampling_rate,
                    cpu_cores,
                    cut_preprocess,
                    process_effects,
                    chunk_len,
                    overlap_len,
                    normalization_mode,
                ],
                outputs=[preprocess_output_info],
                **queue_options,
            )

    # Extract section
    with step_card(3, "提取声音特征", description="点击提取特征，让系统分析音高和发音。看到完成提示后再开始训练。"):
        with gr.Row():
            f0_method = gr.Dropdown(
                filterable=False,
                label=i18n("Pitch extraction algorithm"),
                info=i18n(
                    "Pitch extraction algorithm to use for the audio conversion. The default algorithm is rmvpe, which is recommended for most cases."
                ),
                choices=[
                    "crepe",
                    "rmvpe",
                    # "fcpe"
                ],
                value="rmvpe",
                interactive=True,
            )

            embedder_model = gr.Dropdown(
                filterable=False,
                label=i18n("Embedder Model"),
                info=i18n("Model used for learning speaker embedding."),
                choices=[
                    "contentvec",
                    # "spin",
                    "spin-v2",
                    # "chinese-hubert-base",
                    # "japanese-hubert-base",
                    # "korean-hubert-base",
                    "custom",
                ],
                value="contentvec",
                interactive=True,
            )
        include_mutes = gr.Slider(
            0,
            10,
            2,
            step=1,
            label=i18n("Silent training files"),
            info=i18n(
                "Adding several silent files to the training set enables the model to handle pure silence in inferred audio files. Select 0 if your dataset is clean and already contains segments of pure silence."
            ),
            value=True,
            interactive=True,
        )
        with gr.Row(visible=False) as embedder_custom:
            with gr.Accordion(i18n("Custom Embedder"), open=True):
                with gr.Row():
                    embedder_model_custom = gr.Dropdown(
                        label=i18n("Select Custom Embedder"),
                        choices=path_choices(refresh_embedders_folders()),
                        interactive=True,
                        allow_custom_value=True,
                    )
                    refresh_embedders_button = gr.Button(i18n("Refresh embedders"))
                folder_name_input = gr.Textbox(
                    label=i18n("Folder Name"), interactive=True
                )
                with gr.Row():
                    bin_file_upload = gr.File(
                        label=i18n("Upload .bin"), type="filepath", interactive=True
                    )
                    config_file_upload = gr.File(
                        label=i18n("Upload .json"), type="filepath", interactive=True
                    )
                move_files_button = gr.Button(
                    i18n("Move files to custom embedder folder")
                )

        extract_output_info = gr.Textbox(
            label=i18n("Feature extraction output"),
            info=i18n("The output information will be displayed here."),
            value="",
            max_lines=8,
            interactive=False,
        )
        extract_button = gr.Button(i18n("Extract Features"), variant="primary")
        extract_button.click(
            fn=_extract_with_toast,
            inputs=[
                queue_state,
                model_name,
                f0_method,
                cpu_cores,
                gpu,
                sampling_rate,
                embedder_model,
                embedder_model_custom,
                include_mutes,
            ],
            outputs=[extract_output_info],
            **queue_options,
        )

    # Training section
    with step_card(4, "训练声线", description="点击开始训练，等待完成。训练后需要配套索引，如果尚未生成，请点击生成索引。"):
        with gr.Row():
            batch_size = gr.Slider(
                1,
                64,
                4,
                step=1,
                label=i18n("Batch Size"),
                info=i18n(
                    "It's advisable to align it with the available VRAM of your GPU. A setting of 4 offers improved accuracy but slower processing, while 8 provides faster and standard results."
                ),
                interactive=True,
            )
            save_every_epoch = gr.Slider(
                1,
                100,
                10,
                step=1,
                label=i18n("Save Every Epoch"),
                info=i18n("Determine at how many epochs the model will saved at."),
                interactive=True,
            )
            total_epoch = gr.Slider(
                1,
                10000,
                200,
                step=1,
                label=i18n("Total Epoch"),
                info=i18n(
                    "Specifies the overall quantity of epochs for the model training process."
                ),
                interactive=True,
            )
        with gr.Accordion(i18n("Advanced Settings"), open=False):
            with gr.Row():
                with gr.Column():
                    save_only_latest = gr.Checkbox(
                        label=i18n("Save Only Latest"),
                        info=i18n(
                            "Enabling this setting will result in the G and D files saving only their most recent versions, effectively conserving storage space."
                        ),
                        value=True,
                        interactive=True,
                    )
                    save_every_weights = gr.Checkbox(
                        label=i18n("Save Every Weights"),
                        info=i18n(
                            "This setting enables you to save the weights of the model at the conclusion of each epoch."
                        ),
                        value=True,
                        interactive=True,
                    )
                    pretrained = gr.Checkbox(
                        label=i18n("Pretrained"),
                        info=i18n(
                            "Utilize pretrained models when training your own. This approach reduces training duration and enhances overall quality."
                        ),
                        value=True,
                        interactive=True,
                    )
                with gr.Column():
                    cleanup = gr.Checkbox(
                        label=i18n("Fresh Training"),
                        info=i18n(
                            "Enable this setting only if you are training a new model from scratch or restarting the training. Deletes all previously generated weights and tensorboard logs."
                        ),
                        value=False,
                        interactive=True,
                    )
                    cache_dataset_in_gpu = gr.Checkbox(
                        label=i18n("Cache Dataset in GPU"),
                        info=i18n(
                            "Cache the dataset in GPU memory to speed up the training process."
                        ),
                        value=False,
                        interactive=True,
                    )
                    checkpointing = gr.Checkbox(
                        label=i18n("Checkpointing"),
                        info=i18n(
                            "Enables memory-efficient training. This reduces VRAM usage at the cost of slower training speed. It is useful for GPUs with limited memory (e.g., <6GB VRAM) or when training with a batch size larger than what your GPU can normally accommodate."
                        ),
                        value=auto_enable_checkpointing(),
                        interactive=True,
                    )
                    shutdown_check = gr.Checkbox(
                        label=i18n("Shutdown after finishing"),
                        info=i18n(
                            "Automatically shut down computer when training is finished."
                        ),
                        value=False,
                        interactive=True,
                    )
            with gr.Row():
                custom_pretrained = gr.Checkbox(
                    label=i18n("Custom Pretrained"),
                    info=i18n(
                        "Utilizing custom pretrained models can lead to superior results, as selecting the most suitable pretrained models tailored to the specific use case can significantly enhance performance."
                    ),
                    value=False,
                    interactive=True,
                )
            with gr.Row():
                with gr.Column(visible=False) as pretrained_custom_settings:
                    with gr.Accordion(i18n("Pretrained Custom Settings")):
                        upload_pretrained = gr.File(
                            label=i18n("Upload Pretrained Model"),
                            type="filepath",
                            interactive=True,
                        )
                        refresh_custom_pretaineds_button = gr.Button(
                            i18n("Refresh Custom Pretraineds")
                        )
                        g_pretrained_path = gr.Dropdown(
                            label=i18n("Custom Pretrained G"),
                            info=i18n(
                                "Select the custom pretrained model for the generator."
                            ),
                            choices=path_choices(sorted(pretraineds_list_g)),
                            interactive=True,
                            allow_custom_value=True,
                        )
                        d_pretrained_path = gr.Dropdown(
                            label=i18n("Custom Pretrained D"),
                            info=i18n(
                                "Select the custom pretrained model for the discriminator."
                            ),
                            choices=path_choices(sorted(pretraineds_list_d)),
                            interactive=True,
                            allow_custom_value=True,
                        )

            index_algorithm = gr.Dropdown(
                filterable=False,
                label=i18n("Index Algorithm"),
                info=i18n(
                    "KMeans is a clustering algorithm that divides the dataset into K clusters. This setting is particularly useful for large datasets."
                ),
                choices=["Auto", "Faiss", "KMeans"],
                value="Auto",
                interactive=True,
            )

        def enforce_terms(state, terms_accepted, *args):
            reset_buttons = (gr.update(visible=True), gr.update(visible=False))
            if not terms_accepted:
                message = i18n("You must agree to the Terms of Use to proceed.")
                gr.Info(message)
                yield message, *reset_buttons
                return

            def train(*params):
                gr.Info(i18n("Training started..."))
                return run_train_script(*params)

            # This runs only when the queued training request actually starts.
            # A single callback also snapshots all settings at the original click.
            yield gr.skip(), gr.update(visible=False), gr.update(visible=True)
            try:
                result = _run_training_step(state, 3, train, args)
            except Exception:
                yield gr.skip(), *reset_buttons
                raise
            yield result, *reset_buttons

        terms_checkbox = gr.Checkbox(
            label=i18n("I agree to the terms of use"),
            info=i18n(
                "Please ensure compliance with the terms and conditions detailed in [this document](https://github.com/IAHispano/Applio/blob/main/TERMS_OF_USE.md) before proceeding with your training."
            ),
            value=False,
            interactive=True,
        )
        train_output_info = gr.Textbox(
            label=i18n("Training output"),
            info=i18n("The output information will be displayed here."),
            value="",
            max_lines=8,
            interactive=False,
        )

        with gr.Row():
            train_button = gr.Button(i18n("Start Training"), variant="primary")

            stop_train_button = gr.Button(i18n("Stop Training"), visible=False)
            stop_train_button.click(
                fn=stop_train,
                inputs=[model_name],
                outputs=[],
                queue=False,
            )

            index_button = gr.Button(i18n("Generate Index"))
            indexed = index_button.click(
                fn=_index_in_queue,
                inputs=[queue_state, model_name, index_algorithm],
                outputs=[train_output_info],
                **queue_options,
            )

    # Export Model section
    with step_card(5, "保存与试听", description="到「模型调试」刷新列表，选择新声线试唱。需要备份时，再导出对应的模型和索引。"):
        if os.getenv("COLAB_RELEASE_TAG"):
            gr.Markdown(
                i18n(
                    "The 'Upload' button packages the model into a .zip file and saves it to the ApplioExported folder in your Google Drive."
                )
            )
        with gr.Row():
            with gr.Column():
                pth_file_export = gr.File(
                    label=i18n("Exported Pth file"),
                    type="filepath",
                    value=None,
                    interactive=False,
                )
                pth_dropdown_export = gr.Dropdown(
                    label=i18n("Pth file"),
                    info=i18n("Select the pth file to be exported"),
                    choices=path_choices(get_pth_list()),
                    value=None,
                    interactive=True,
                    allow_custom_value=True,
                )
            with gr.Column():
                index_file_export = gr.File(
                    label=i18n("Exported Index File"),
                    type="filepath",
                    value=None,
                    interactive=False,
                )
                index_dropdown_export = gr.Dropdown(
                    label=i18n("Index File"),
                    info=i18n("Select the index file to be exported"),
                    choices=path_choices(get_index_list()),
                    value=None,
                    interactive=True,
                    allow_custom_value=True,
                )
        with gr.Row():
            with gr.Column():
                refresh_export = gr.Button(i18n("Refresh trained models and indexes"))
                if os.getenv("COLAB_RELEASE_TAG"):
                    upload_exported = gr.Button(i18n("Upload"))
                    upload_exported.click(
                        fn=upload_to_google_drive,
                        inputs=[pth_dropdown_export, index_dropdown_export, model_name],
                        outputs=[],
                    )

            def toggle_visible(checkbox):
                return gr.update(visible=checkbox)

            def toggle_pretrained(pretrained, custom_pretrained):
                if not custom_pretrained:
                    return gr.update(visible=pretrained), gr.update(visible=False)
                else:
                    return gr.update(visible=pretrained), gr.update(visible=pretrained)

            def download_prerequisites():
                gr.Info(
                    i18n(
                        "Checking for prerequisites with pitch guidance... Missing files will be downloaded. If you already have them, this step will be skipped."
                    )
                )
                run_prerequisites_script(
                    pretraineds_hifigan=True,
                    models=False,
                    exe=False,
                )
                gr.Info(
                    i18n(
                        "Prerequisites check complete. Missing files were downloaded, and you may now start preprocessing."
                    )
                )

            def toggle_visible_embedder_custom(embedder_model):
                if embedder_model == "custom":
                    return {"visible": True, "__type__": "update"}
                return {"visible": False, "__type__": "update"}

            def toggle_architecture(architecture):
                if architecture == "Applio":
                    return {
                        "choices": ["32000", "40000", "48000"],
                        "__type__": "update",
                    }, {
                        "interactive": True,
                        "__type__": "update",
                    }
                else:
                    return {
                        "choices": ["32000", "40000", "48000"],
                        "__type__": "update",
                        "value": "40000",
                    }, {"interactive": False, "__type__": "update", "value": "HiFi-GAN"}

            def toggle_vocoder(vocoder):
                if vocoder == "HiFi-GAN":
                    return {
                        "choices": ["32000", "40000", "48000"],
                        "__type__": "update",
                        "value": "40000",
                    }
                else:
                    return {
                        "choices": ["24000", "32000"],
                        "__type__": "update",
                        "value": "32000",
                    }

            architecture.change(
                fn=toggle_architecture,
                inputs=[architecture],
                outputs=[sampling_rate, vocoder],
            )
            vocoder.change(
                fn=toggle_vocoder,
                inputs=[vocoder],
                outputs=[sampling_rate],
            )
            refresh.click(
                fn=refresh_models_and_datasets,
                inputs=[],
                outputs=[model_name, dataset_path],
            )
            dataset_creator.change(
                fn=toggle_visible,
                inputs=[dataset_creator],
                outputs=[dataset_creator_settings],
            )
            upload_audio_dataset.upload(
                fn=save_drop_dataset_audio,
                inputs=[upload_audio_dataset, dataset_name],
                outputs=[upload_audio_dataset, dataset_path],
            )
            embedder_model.change(
                fn=toggle_visible_embedder_custom,
                inputs=[embedder_model],
                outputs=[embedder_custom],
            )
            embedder_model.change(
                fn=toggle_visible_embedder_custom,
                inputs=[embedder_model],
                outputs=[embedder_custom],
            )
            move_files_button.click(
                fn=create_folder_and_move_files,
                inputs=[folder_name_input, bin_file_upload, config_file_upload],
                outputs=[],
            )
            refresh_embedders_button.click(
                fn=lambda: gr.update(choices=path_choices(refresh_embedders_folders())),
                inputs=[],
                outputs=[embedder_model_custom],
            )
            pretrained.change(
                fn=toggle_pretrained,
                inputs=[pretrained, custom_pretrained],
                outputs=[custom_pretrained, pretrained_custom_settings],
            )
            custom_pretrained.change(
                fn=toggle_visible,
                inputs=[custom_pretrained],
                outputs=[pretrained_custom_settings],
            )
            refresh_custom_pretaineds_button.click(
                fn=refresh_custom_pretraineds,
                inputs=[],
                outputs=[g_pretrained_path, d_pretrained_path],
            )
            upload_pretrained.upload(
                fn=save_drop_model,
                inputs=[upload_pretrained],
                outputs=[upload_pretrained],
            )
            trained = train_button.click(
                fn=enforce_terms,
                inputs=[
                    queue_state,
                    terms_checkbox,
                    model_name,
                    save_every_epoch,
                    save_only_latest,
                    save_every_weights,
                    total_epoch,
                    sampling_rate,
                    batch_size,
                    gpu,
                    pretrained,
                    cleanup,
                    index_algorithm,
                    cache_dataset_in_gpu,
                    custom_pretrained,
                    g_pretrained_path,
                    d_pretrained_path,
                    vocoder,
                    checkpointing,
                    shutdown_check,
                ],
                outputs=[train_output_info, train_button, stop_train_button],
                **queue_options,
            )

            pth_dropdown_export.change(
                fn=export_pth,
                inputs=[pth_dropdown_export],
                outputs=[pth_file_export],
            )
            index_dropdown_export.change(
                fn=export_index,
                inputs=[index_dropdown_export],
                outputs=[index_file_export],
            )
            refresh_export.click(
                fn=refresh_pth_and_index_list,
                inputs=[],
                outputs=[pth_dropdown_export, index_dropdown_export],
            )
    return trained, indexed
