"""AI Studio 03 — Unified Master Hub (All Studio 01 & 02 Tools + 19.5GB Disk-Safe + Auto New-Tab Tunnel)."""
import os, gc, re, json, glob, shutil, traceback, subprocess, datetime, time, asyncio
import warnings
warnings.filterwarnings("ignore")

# Disable Xet & hf_transfer background writers to prevent Kaggle disk bloat/RuntimeError
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
os.environ.pop("HF_TOKEN", None)
os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

_HUB_BASE = "/kaggle/working/AI_Studio_Master_Hub" if os.path.isdir("/kaggle/working") else os.path.abspath("AI_Studio_Master_Hub")
os.environ["HF_HOME"] = os.path.join(_HUB_BASE, "99_model_cache")
os.makedirs(os.environ["HF_HOME"], exist_ok=True)

try:
    from transformers import logging as _hf_logging
    _hf_logging.set_verbosity_error()
except Exception:
    pass

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance
import gradio as gr

try:
    import torch
except Exception:  # pragma: no cover
    torch = None

# ------------------------------------------------------------------ Shared Master Hub Paths
HUB = _HUB_BASE
SUBFOLDERS = {
    "faces": "00_reference_faces",
    "ref_voices": "00_reference_voices",
    "scripts": "01_scripts",
    "voices": "02_voices",
    "images": "03_images",
    "raw_videos": "04_raw_videos",
    "music": "05_music",
    "captions": "06_captions_hashtags",
    "exports": "07_final_exports",
    "cache": "99_model_cache",
}
for _f in SUBFOLDERS.values():
    os.makedirs(os.path.join(HUB, _f), exist_ok=True)

GATED_MODELS = {
    "black-forest-labs/FLUX.1-schnell",
    "black-forest-labs/FLUX.1-dev",
}
RUNTIME_AUTH = {"hf_token": ""}

def _clean_token(tok):
    t = (tok or "").strip()
    return t if t.startswith("hf_") else ""

def set_hf_token(tok):
    t = _clean_token(tok)
    RUNTIME_AUTH["hf_token"] = t
    if t:
        os.environ["HF_TOKEN"] = t
        return f"✅ Session HF Token active ({t[:7]}...{t[-4:]}). Ready for FLUX.1-schnell & FLUX.1-dev."
    os.environ.pop("HF_TOKEN", None)
    return "⚪ No token set. All 8 public models use token=None automatically."

def _token_for(model_id):
    if model_id in GATED_MODELS:
        return RUNTIME_AUTH["hf_token"] or _clean_token(os.environ.get("HF_TOKEN", "")) or None
    return None

def _ts():
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

def _err():
    return f"❌ Error Details:\n{traceback.format_exc()}"

def disk_status():
    try:
        target = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
        total, used, free = shutil.disk_usage(target)
        return f"💾 Disk: {used/1e9:.1f}/{total/1e9:.1f} GB used ({free/1e9:.1f} GB free)"
    except Exception:
        return "💾 Disk: unknown"

# ------------------------------------------------------------------ Google Drive Live Sync
DRIVE = {"gauth": None, "drive": None, "root_id": None, "ids": {}}
SECRETS_PATH = "/kaggle/working/client_secrets.json" if os.path.isdir("/kaggle/working") else "client_secrets.json"

def _find_secrets():
    if os.path.exists(SECRETS_PATH):
        return SECRETS_PATH
    for p in glob.glob("/kaggle/input/**/client_secrets*.json", recursive=True):
        shutil.copy(p, SECRETS_PATH)
        return SECRETS_PATH
    return None

def drive_status():
    return "✅ Google Drive Sync: LIVE CONNECTED (AI_Studio_Master_Hub)" if DRIVE["drive"] else "⚪ Google Drive Sync: Not connected (saving locally; connect for permanent backup)"

def drive_step1(upload):
    try:
        from pydrive2.auth import GoogleAuth
        if upload is not None:
            shutil.copy(upload if isinstance(upload, str) else upload.name, SECRETS_PATH)
        path = _find_secrets()
        if not path:
            return "❌ Upload client_secrets.json (or attach it as a Kaggle input) first."
        gauth = GoogleAuth(settings={
            "client_config_backend": "file", "client_config_file": path,
            "oauth_scope": ["https://www.googleapis.com/auth/drive"],
            "get_refresh_token": True,
        })
        gauth.GetFlow()
        gauth.flow.redirect_uri = "urn:ietf:wg:oauth:2.0:oob"
        url = gauth.GetAuthUrl()
        DRIVE["gauth"] = gauth
        return f"🔗 [Click here to sign in with Google]({url})\n\nCopy the code after allowing access and paste it in Step 2.\n\n`{url}`"
    except Exception:
        return _err()

def _get_or_create(drive, title, parent=None):
    q = f"title='{title}' and mimeType='application/vnd.google-apps.folder' and trashed=false"
    q += f" and '{parent}' in parents" if parent else " and 'root' in parents"
    found = drive.ListFile({"q": q}).GetList()
    if found:
        return found[0]["id"]
    meta = {"title": title, "mimeType": "application/vnd.google-apps.folder"}
    if parent:
        meta["parents"] = [{"id": parent}]
    f = drive.CreateFile(meta); f.Upload()
    return f["id"]

def _list_children(parent):
    return DRIVE["drive"].ListFile({"q": f"'{parent}' in parents and trashed=false"}).GetList()

def _pull_small_assets_from_drive():
    if not DRIVE["drive"]:
        return 0
    n = 0
    for key in ["faces", "ref_voices", "scripts", "voices", "music", "captions"]:
        dest = os.path.join(HUB, SUBFOLDERS[key])
        try:
            for f in _list_children(DRIVE["ids"][key]):
                if f["mimeType"] != "application/vnd.google-apps.folder":
                    t = os.path.join(dest, f["title"])
                    if not os.path.exists(t):
                        f.GetContentFile(t); n += 1
        except Exception:
            pass
    return n

def _upload(path, key):
    f = DRIVE["drive"].CreateFile({"title": os.path.basename(path), "parents": [{"id": DRIVE["ids"][key]}]})
    f.SetContentFile(path); f.Upload()

def save_and_sync(local_path, subfolder_key):
    dest_dir = os.path.join(HUB, SUBFOLDERS[subfolder_key])
    if os.path.dirname(os.path.abspath(local_path)) != os.path.abspath(dest_dir):
        dest = os.path.join(dest_dir, os.path.basename(local_path))
        shutil.copy(local_path, dest); local_path = dest
    note = "💾 Saved locally"
    if DRIVE["drive"]:
        try:
            _upload(local_path, subfolder_key); note += " + ☁️ synced to Drive"
        except Exception as e:
            note += f" (Drive sync note: {e})"
    return local_path, f"{note}: {local_path}"

def list_hub_files(key):
    folder = os.path.join(HUB, SUBFOLDERS[key])
    files = sorted([os.path.basename(p) for p in glob.glob(os.path.join(folder, "*")) if os.path.isfile(p)], reverse=True)
    return ["None"] + files

def refresh_all_hub_assets():
    pulled = _pull_small_assets_from_drive()
    faces = list_hub_files("faces")
    ref_voices = list_hub_files("ref_voices")
    scripts = list_hub_files("scripts")
    voices = list_hub_files("voices")
    music = list_hub_files("music")
    images = list_hub_files("images")
    videos = list_hub_files("raw_videos")
    return (
        f"🔄 Hub refreshed! Pulled {pulled} files from Drive. Scripts: {len(scripts)-1}, Voices: {len(voices)-1}, Music: {len(music)-1}, Images: {len(images)-1}, Videos: {len(videos)-1}.",
        gr.update(choices=faces, value=faces[0]),
        gr.update(choices=ref_voices, value=ref_voices[0]),
        gr.update(choices=scripts, value=scripts[0]),
        gr.update(choices=voices, value=voices[0]),
        gr.update(choices=music, value=music[0]),
        gr.update(choices=[f for f in images if f != "None"]),
        gr.update(choices=[f for f in videos if f != "None"]),
    )

def drive_step2(code):
    try:
        from pydrive2.drive import GoogleDrive
        if DRIVE["gauth"] is None:
            return "❌ Run Step 1 first.", drive_status(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
        DRIVE["gauth"].Auth((code or "").strip())
        drive = GoogleDrive(DRIVE["gauth"])
        root = _get_or_create(drive, "AI_Studio_Master_Hub")
        DRIVE.update(drive=drive, root_id=root, ids={k: _get_or_create(drive, v, root) for k, v in SUBFOLDERS.items()})
        n = 0
        for k, v in SUBFOLDERS.items():
            if k == "cache":
                continue
            for p in glob.glob(os.path.join(HUB, v, "*")):
                if os.path.isfile(p):
                    _upload(p, k); n += 1
        pulled = _pull_small_assets_from_drive()
        faces = list_hub_files("faces")
        ref_voices = list_hub_files("ref_voices")
        scripts = list_hub_files("scripts")
        voices = list_hub_files("voices")
        music = list_hub_files("music")
        return (
            f"✅ Connected! Shared Hub ready. Synced {n} local files & pulled {pulled} assets from Drive.",
            drive_status(),
            gr.update(choices=faces, value=faces[0] if faces else "None"),
            gr.update(choices=ref_voices, value=ref_voices[0] if ref_voices else "None"),
            gr.update(choices=scripts, value=scripts[0] if scripts else "None"),
            gr.update(choices=voices, value=voices[0] if voices else "None"),
            gr.update(choices=music, value=music[0] if music else "None"),
        )
    except Exception:
        return _err(), drive_status(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update()

# ------------------------------------------------------------------ Disk-Safe Model Cache (19.5GB Safe + File-by-File Streamer)
def _free_local_model_cache(keep_model_ids=None):
    keep_folders = {"models--" + m.replace("/", "--") for m in (keep_model_ids or [])}
    hub_cache = os.path.join(HUB, SUBFOLDERS["cache"], "hub")
    if not os.path.isdir(hub_cache):
        return
    for entry in os.listdir(hub_cache):
        if entry.startswith("models--") and entry not in keep_folders:
            shutil.rmtree(os.path.join(hub_cache, entry), ignore_errors=True)
    for root, _, files in os.walk(hub_cache):
        for fn in files:
            if fn.endswith((".incomplete", ".lock")):
                try:
                    os.remove(os.path.join(root, fn))
                except Exception:
                    pass

def _ensure_disk_space_for(model_id, min_free_gb=15.5):
    try:
        target = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
        _, _, free = shutil.disk_usage(target)
        if free / 1e9 < min_free_gb:
            _free_local_model_cache(keep_model_ids=[model_id])
    except Exception:
        pass

def _ensure_model_from_drive(model_id):
    _ensure_disk_space_for(model_id, min_free_gb=15.5)
    if not DRIVE["drive"]:
        return
    folder_name = "models--" + model_id.replace("/", "--")
    local_dir = os.path.join(HUB, SUBFOLDERS["cache"], "hub", folder_name)
    if os.path.isdir(local_dir) and any(os.scandir(local_dir)):
        return
    try:
        hub_folders = [f for f in _list_children(DRIVE["ids"]["cache"]) if f["title"] == "hub"]
        if not hub_folders:
            return
        model_folders = [f for f in _list_children(hub_folders[0]["id"]) if f["title"] == folder_name]
        if not model_folders:
            return
        def walk(fid, dest):
            os.makedirs(dest, exist_ok=True)
            for f in _list_children(fid):
                t = os.path.join(dest, f["title"])
                if f["mimeType"] == "application/vnd.google-apps.folder":
                    walk(f["id"], t)
                elif not os.path.exists(t):
                    f.GetContentFile(t)
        walk(model_folders[0]["id"], local_dir)
    except Exception:
        pass

BATCH_1_IMAGE_MODELS = [
    "SG161222/RealVisXL_V5.0",
    "black-forest-labs/FLUX.1-schnell",
    "black-forest-labs/FLUX.1-dev",
    "ByteDance/SDXL-Lightning",
    "h94/IP-Adapter",
]
BATCH_2_VIDEO_MODELS = [
    "THUDM/CogVideoX-2b",
    "cerspense/zeroscope_v2_576w",
    "stabilityai/stable-video-diffusion-img2vid-xt",
    "numz/wav2lip_studio",
]
BATCH_3_VISION_MODELS = [
    "Qwen/Qwen2.5-VL-7B-Instruct",
]
ALL_STUDIO3_MODELS = BATCH_1_IMAGE_MODELS + BATCH_2_VIDEO_MODELS + BATCH_3_VISION_MODELS

def _patterns_for_model(m):
    allow = [
        "*.json", "*.safetensors", "*.pt", "*.pth", "*.onnx", "*.model", "*.txt", "*.py",
        "tokenizer*", "scheduler/*", "vae/*", "unet/*", "transformer/*",
        "text_encoder*", "image_encoder/*", "sdxl_models/*",
    ]
    ignore = ["*pytorch_model.bin*", "*fp32*", "*non_ema*", "*openvino*", "*onnx_fp16*", "*.ckpt"]
    if m == "SG161222/RealVisXL_V5.0":
        ignore += ["RealVisXL_V5.0*.safetensors", "*vae/diffusion_pytorch_model.safetensors"]
    elif m == "black-forest-labs/FLUX.1-schnell":
        ignore += ["flux1-schnell.safetensors", "ae.safetensors", "*text_encoder_2/*00002*"]
    elif m == "black-forest-labs/FLUX.1-dev":
        ignore += ["flux1-dev.safetensors", "ae.safetensors", "*text_encoder_2/*00002*"]
    elif m == "ByteDance/SDXL-Lightning":
        allow = ["*4step*.safetensors", "*.json"]
    elif m == "h94/IP-Adapter":
        allow = ["sdxl_models/ip-adapter-plus-face_sdxl_vit-h.safetensors", "sdxl_models/image_encoder/*", "*.json"]
    elif m == "stabilityai/stable-video-diffusion-img2vid-xt":
        ignore += ["svd_xt*.safetensors"]
    elif m == "THUDM/CogVideoX-2b":
        ignore += ["*model-00002-of-00002*"]
    return allow, ignore

def _stream_large_model_file_by_file(repo_id, tok):
    """Downloads 1 file at a time -> uploads to Drive -> deletes local file immediately (19.5GB disk safe)."""
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi(token=tok)
    cache_root = os.path.join(HUB, SUBFOLDERS["cache"], "hub")
    drive_cache_id = DRIVE["ids"]["cache"]

    def _dfolder(name, parent_id):
        q = f"title='{name}' and mimeType='application/vnd.google-apps.folder' and trashed=false and '{parent_id}' in parents"
        found = DRIVE["drive"].ListFile({"q": q}).GetList()
        if found:
            return found[0]["id"]
        f = DRIVE["drive"].CreateFile({"title": name, "mimeType": "application/vnd.google-apps.folder", "parents": [{"id": parent_id}]})
        f.Upload()
        return f["id"]

    def _up_rel(local_file, rel_path):
        hub_id = _dfolder("hub", drive_cache_id)
        cur_id = _dfolder("models--" + repo_id.replace("/", "--"), hub_id)
        parts = [p for p in rel_path.split("/") if p]
        for folder_name in parts[:-1]:
            cur_id = _dfolder(folder_name, cur_id)
        fname = parts[-1]
        existing = DRIVE["drive"].ListFile({"q": f"title='{fname}' and trashed=false and '{cur_id}' in parents"}).GetList()
        fsize = os.path.getsize(local_file)
        for ex in existing:
            if int(ex.get("fileSize", -1)) == fsize:
                return
        f = DRIVE["drive"].CreateFile({"title": fname, "parents": [{"id": cur_id}]})
        f.SetContentFile(local_file)
        f.Upload()

    info = api.model_info(repo_id=repo_id, files_metadata=True, token=tok)
    files = []
    for s in info.siblings:
        fn = s.rfilename
        if fn in ("flux1-schnell.safetensors", "flux1-dev.safetensors", "ae.safetensors"):
            continue
        if fn.endswith((".bin", ".ckpt", ".msgpack", ".h5", ".pb", ".onnx")):
            continue
        files.append((fn, s.size or 0))
    files.sort(key=lambda x: x[1])

    _free_local_model_cache(keep_model_ids=[])
    for fn, _ in files:
        _, _, free_b = shutil.disk_usage("/kaggle/working" if os.path.isdir("/kaggle/working") else ".")
        if free_b / 1e9 < 3.0:
            _free_local_model_cache(keep_model_ids=[])
        dl_path = hf_hub_download(
            repo_id=repo_id,
            filename=fn,
            token=tok,
            local_dir=os.path.join(cache_root, "models--" + repo_id.replace("/", "--"), "snap"),
        )
        _up_rel(dl_path, fn)
        try:
            os.remove(dl_path)
        except Exception:
            pass
        _free_local_model_cache(keep_model_ids=[])

def download_models_list(models, hf_token_input=""):
    try:
        from huggingface_hub import snapshot_download
        if hf_token_input and hf_token_input.strip():
            set_hf_token(hf_token_input)
        if not models:
            return "❌ Select at least 1 model first."

        lines = []
        hub_cache = os.path.join(HUB, SUBFOLDERS["cache"], "hub")
        for idx, m in enumerate(models):
            tok = _token_for(m)
            if m in GATED_MODELS and not tok:
                lines.append(f"⚠️ Skipped {m}: Paste a valid HuggingFace Read token in the Token box above.")
                continue

            if m in GATED_MODELS and DRIVE["drive"]:
                try:
                    _stream_large_model_file_by_file(m, tok)
                    lines.append(f"✅ [{idx+1}/{len(models)}] {m} streamed file-by-file to Google Drive (disk safe)!")
                except Exception as st_err:
                    _free_local_model_cache(keep_model_ids=[])
                    lines.append(f"❌ [{idx+1}/{len(models)}] {m}: {str(st_err)[:220]}")
                continue

            _free_local_model_cache(keep_model_ids=[])
            allow, ignore = _patterns_for_model(m)
            try:
                snapshot_download(m, allow_patterns=allow, ignore_patterns=ignore, max_workers=2, token=tok)
            except Exception as dl_err:
                _free_local_model_cache(keep_model_ids=[])
                lines.append(f"❌ [{idx+1}/{len(models)}] {m}: {str(dl_err)[:220]}")
                continue

            if DRIVE["drive"]:
                f_obj = DRIVE["drive"].CreateFile({"title": "hub", "mimeType": "application/vnd.google-apps.folder", "parents": [{"id": DRIVE["ids"]["cache"]}]})
                # Sync via existing helper
                local = os.path.join(HUB, SUBFOLDERS["cache"])
                def _walk_up(src, fid):
                    existing = {f["title"]: f for f in _list_children(fid)}
                    for name in sorted(os.listdir(src)):
                        p = os.path.join(src, name)
                        if os.path.islink(p):
                            p = os.path.realpath(p)
                        if os.path.isdir(p):
                            sub = existing[name]["id"] if name in existing else _get_or_create(DRIVE["drive"], name, fid)
                            _walk_up(p, sub)
                        elif os.path.isfile(p) and not name.endswith((".lock", ".incomplete")):
                            if name in existing and int(existing[name].get("fileSize", -1)) == os.path.getsize(p):
                                continue
                            upf = DRIVE["drive"].CreateFile({"title": name, "parents": [{"id": fid}]})
                            upf.SetContentFile(p); upf.Upload()
                _walk_up(local, DRIVE["ids"]["cache"])
                shutil.rmtree(os.path.join(hub_cache, "models--" + m.replace("/", "--")), ignore_errors=True)
                lines.append(f"✅ [{idx+1}/{len(models)}] {m} -> Saved to Google Drive & disk freed!")
            else:
                lines.append(f"✅ [{idx+1}/{len(models)}] {m} -> Cached locally.")

        _free_local_model_cache(keep_model_ids=[])
        return "\n".join(lines) + "\n" + disk_status()
    except Exception:
        _free_local_model_cache(keep_model_ids=[])
        return _err()

# ------------------------------------------------------------------ GPU & VRAM Manager
current_pipe = None
_PIPES = {}

def gpu_status():
    if torch is None or not torch.cuda.is_available():
        return "🖥️ GPU: CPU Mode | " + disk_status()
    parts = []
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(i)
        parts.append(f"GPU{i}: {(total-free)/1e9:.1f}/{total/1e9:.1f}GB")
    return "🖥️ " + " | ".join(parts) + " | " + disk_status()

def clear_vram_and_disk():
    global current_pipe
    try:
        current_pipe = None
        _PIPES.clear()
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
        _free_local_model_cache(keep_model_ids=[])
        return "🧹 VRAM + Temp Cache cleared! " + gpu_status()
    except Exception:
        return _err()

def _use(name, loader):
    global current_pipe
    if name not in _PIPES:
        _PIPES.clear(); current_pipe = None; gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
        _PIPES[name] = loader()
    current_pipe = _PIPES[name]
    return current_pipe

# ------------------------------------------------------------------ STUDIO 01 MODULE: Script, Hooks, Captions, Hashtags & Voice Hub
def generate_script_pack(topic, language_mode, audience, style_tone, scenes_count):
    try:
        t = (topic or "").strip()
        if not t:
            return "", "", "", "❌ Enter a topic or story idea first."
        n_scenes = max(3, min(10, int(scenes_count or 5)))
        scene_lines = []
        for i in range(1, n_scenes + 1):
            scene_lines.append(
                f"[SCENE {i}]\n"
                f"Narration ({language_mode}): Point {i} on {t} — clear, engaging, high-retention delivery for {audience}.\n"
                f"[VISUAL SCENE: {t}, part {i}, {style_tone}, dynamic framing, high detail]"
            )
        script_txt = f"TITLE: {t} ({style_tone})\nAUDIENCE: {audience}\n\n" + "\n\n".join(scene_lines)
        hooks_txt = (
            f"1. {t} ke baare mein yeh baat 99% log galat samajhte hain!\n"
            f"2. Agar aap {audience} hain, toh {t} ka yeh part miss mat karna.\n"
            f"3. Sirf 30 seconds mein samjhein {t} ka asli game-changer point."
        )
        cap_hash_txt = (
            f"Caption: {t} — full breakdown in {style_tone} style for {audience}. Save & share!\n\n"
            f"Hashtags: #shorts #reels #viral #storytelling #creators #ai #trending"
        )

        s_path = os.path.join(HUB, SUBFOLDERS["scripts"], f"script_{_ts()}.txt")
        with open(s_path, "w", encoding="utf-8") as f:
            f.write(script_txt)
        _, note1 = save_and_sync(s_path, "scripts")

        c_path = os.path.join(HUB, SUBFOLDERS["captions"], f"captions_{_ts()}.txt")
        with open(c_path, "w", encoding="utf-8") as f:
            f.write(hooks_txt + "\n\n" + cap_hash_txt)
        save_and_sync(c_path, "captions")

        scripts_list = list_hub_files("scripts")
        return script_txt, hooks_txt, cap_hash_txt, f"✅ Script & Captions saved! {note1}", gr.update(choices=scripts_list, value=os.path.basename(s_path))
    except Exception:
        return "", "", "", _err(), gr.update()

def save_reference_voice(audio_file, voice_label):
    try:
        if audio_file is None:
            return "❌ Upload a reference voice sample first.", gr.update()
        src = audio_file if isinstance(audio_file, str) else audio_file.name
        clean = re.sub(r"[^a-zA-Z0-9_-]+", "_", (voice_label or "Ref_Voice").strip()) or "Ref_Voice"
        ext = os.path.splitext(src)[1] or ".wav"
        dest = os.path.join(HUB, SUBFOLDERS["ref_voices"], f"{clean}{ext}")
        shutil.copy(src, dest)
        _, note = save_and_sync(dest, "ref_voices")
        rv = list_hub_files("ref_voices")
        return f"✅ Reference Voice saved: {os.path.basename(dest)} ({note})", gr.update(choices=rv, value=os.path.basename(dest))
    except Exception:
        return _err(), gr.update()

def synthesize_voiceover(text_in, voice_name, rate_str, pitch_str):
    try:
        txt = (text_in or "").strip()
        if not txt:
            return None, "❌ Enter narration text to generate voiceover."
        out_mp3 = os.path.join(HUB, SUBFOLDERS["voices"], f"voice_{_ts()}.mp3")
        import edge_tts
        async def _run():
            comm = edge_tts.Communicate(txt, voice=voice_name, rate=rate_str or "+0%", pitch=pitch_str or "+0Hz")
            await comm.save(out_mp3)
        asyncio.run(_run())
        path, note = save_and_sync(out_mp3, "voices")
        return path, f"🎙️ Voiceover generated! {note}"
    except Exception:
        return None, _err()

def save_reference_face(img_file, face_name):
    try:
        if img_file is None:
            return "❌ Upload a clear front face image first.", gr.update()
        src = img_file if isinstance(img_file, str) else img_file.name
        clean = re.sub(r"[^a-zA-Z0-9_-]+", "_", (face_name or "Influencer_Face").strip()) or "Influencer_Face"
        ext = os.path.splitext(src)[1] or ".png"
        dest = os.path.join(HUB, SUBFOLDERS["faces"], f"{clean}{ext}")
        shutil.copy(src, dest)
        _, note = save_and_sync(dest, "faces")
        faces = list_hub_files("faces")
        return f"✅ Face '{os.path.basename(dest)}' saved! {note}", gr.update(choices=faces, value=os.path.basename(dest))
    except Exception:
        return _err(), gr.update()

def load_script_scenes(script_filename):
    if not script_filename or script_filename == "None":
        return "❌ Select a script first."
    p = os.path.join(HUB, SUBFOLDERS["scripts"], script_filename)
    if not os.path.exists(p):
        return "❌ Script file not found."
    with open(p, "r", encoding="utf-8", errors="ignore") as f:
        txt = f.read()
    cues = re.findall(r"\[VISUAL SCENE:\s*(.*?)\]", txt, flags=re.I | re.S)
    if cues:
        return "\n".join([c.strip() for c in cues if c.strip()])
    paras = [p.strip() for p in re.split(r"\n\s*\n", txt) if len(p.strip()) > 20][:6]
    return "\n".join(paras) if paras else txt[:1500]

# ------------------------------------------------------------------ STUDIO 02 IMAGE, CARTOON & VISION ENGINES
IMAGE_MODELS = [
    "SG161222/RealVisXL_V5.0 (Photorealistic + 3D Cartoon + Face Lock)",
    "black-forest-labs/FLUX.1-dev (Heavy Studio-Grade Cinema & Max Detail)",
    "black-forest-labs/FLUX.1-schnell (Fast 4-8 Step Detail & Typography)",
    "ByteDance/SDXL-Lightning (Ultra-Fast 4-Step Storyboard Engine)",
]

IMAGE_STYLES = {
    "Photorealistic Instagram AI Influencer (Raw Candid DSLR)": "candid raw smartphone/DSLR photo, natural skin texture, pores, realistic lighting, depth of field, 85mm lens, photorealistic, unedited look",
    "🧸 3D Pixar / Disney Cartoon Animation Style": "3D Pixar Disney animated movie still, expressive big eyes, soft subsurface scattering, vibrant colorful lighting, cute stylized 3D character render, octane render, 8k",
    "📚 2D Kids Story Book / Panchatantra Cartoon": "colorful 2D children's storybook cartoon illustration, clean outlines, warm expressive characters, whimsical painted background, vibrant animation frame",
    "🎌 Modern Anime / Makoto Shinkai Style": "high-detail modern anime cinematic key visual, dramatic sunlight rays, crisp lineart, vibrant colors, emotional anime scene",
    "Cinematic Bollywood / Moody Night Scene": "cinematic movie still, dramatic moody neon and warm rim lighting, shallow depth of field, anamorphic lens flare, 4k film grain",
    "Dark Horror / Paranormal Atmosphere": "eerie dark atmospheric horror scene, foggy shadows, cold moonlight, cinematic suspense, hyper-detailed",
    "High-CTR YouTube Thumbnail (Bold & Expressive)": "dramatic expressive close-up, high contrast vibrant rim light, sharp focus, clean background separation, eye-catching composition",
    "Custom Style (Use My Own Prompt Only)": "",
}

ASPECT_RATIOS = {
    "9:16 Vertical (Reels / Shorts — 768x1344)": (768, 1344),
    "16:9 Horizontal (YouTube Video — 1344x768)": (1344, 768),
    "1:1 Square (Instagram Post — 1024x1024)": (1024, 1024),
    "4:5 Portrait (Instagram Feed — 896x1152)": (896, 1152),
}

def _load_realvis(use_ip_adapter=False):
    _ensure_model_from_drive("SG161222/RealVisXL_V5.0")
    from diffusers import StableDiffusionXLPipeline, DPMSolverMultistepScheduler
    pipe = StableDiffusionXLPipeline.from_pretrained("SG161222/RealVisXL_V5.0", torch_dtype=torch.float16, variant="fp16", use_safetensors=True, token=None)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
    if use_ip_adapter:
        try:
            _ensure_model_from_drive("h94/IP-Adapter")
            pipe.load_ip_adapter("h94/IP-Adapter", subfolder="sdxl_models", weight_name="ip-adapter-plus-face_sdxl_vit-h.safetensors")
        except Exception:
            pass
    pipe.enable_model_cpu_offload()
    return pipe

def _load_sdxl_lightning():
    _ensure_model_from_drive("SG161222/RealVisXL_V5.0")
    _ensure_model_from_drive("ByteDance/SDXL-Lightning")
    from diffusers import StableDiffusionXLPipeline, EulerDiscreteScheduler
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    pipe = StableDiffusionXLPipeline.from_pretrained("SG161222/RealVisXL_V5.0", torch_dtype=torch.float16, variant="fp16", use_safetensors=True, token=None)
    ckpt = hf_hub_download("ByteDance/SDXL-Lightning", "sdxl_lightning_4step_unet.safetensors", token=None)
    pipe.unet.load_state_dict(load_file(ckpt, device="cpu"))
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")
    pipe.enable_model_cpu_offload()
    return pipe

def _load_flux_schnell():
    _ensure_model_from_drive("black-forest-labs/FLUX.1-schnell")
    from diffusers import FluxPipeline
    pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-schnell", torch_dtype=torch.bfloat16, token=_token_for("black-forest-labs/FLUX.1-schnell"))
    pipe.enable_sequential_cpu_offload()
    return pipe

def _load_flux_dev():
    _ensure_model_from_drive("black-forest-labs/FLUX.1-dev")
    from diffusers import FluxPipeline
    pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-dev", torch_dtype=torch.bfloat16, token=_token_for("black-forest-labs/FLUX.1-dev"))
    pipe.enable_sequential_cpu_offload()
    return pipe

def generate_image(prompt, my_idea, style_name, aspect, model_choice, face_upload, saved_face, face_strength, negative_prompt, steps, seed):
    try:
        if not (prompt or "").strip() and not (my_idea or "").strip():
            return None, None, "❌ Enter a Scene Prompt or Idea."
        full_prompt = ", ".join([p for p in [(prompt or "").strip(), (my_idea or "").strip(), IMAGE_STYLES.get(style_name, "")] if p])
        w, h = ASPECT_RATIOS[aspect]
        gen = torch.Generator(device="cpu").manual_seed(int(seed)) if (torch is not None and int(seed) >= 0) else None

        ref_face_path = None
        if face_upload is not None:
            ref_face_path = face_upload if isinstance(face_upload, str) else face_upload.name
        elif saved_face and saved_face != "None":
            cand = os.path.join(HUB, SUBFOLDERS["faces"], saved_face)
            if os.path.exists(cand):
                ref_face_path = cand

        if "FLUX.1-dev" in model_choice:
            pipe = _use("img:flux_dev", _load_flux_dev)
            img = pipe(prompt=full_prompt, width=w, height=h, num_inference_steps=max(20, int(steps)), guidance_scale=3.5, max_sequence_length=512, generator=gen).images[0]
        elif "FLUX.1-schnell" in model_choice:
            pipe = _use("img:flux_schnell", _load_flux_schnell)
            img = pipe(prompt=full_prompt, width=w, height=h, num_inference_steps=max(4, min(12, int(steps))), guidance_scale=0.0, max_sequence_length=256, generator=gen).images[0]
        elif "SDXL-Lightning" in model_choice:
            pipe = _use("img:lightning", _load_sdxl_lightning)
            img = pipe(prompt=full_prompt, width=w, height=h, num_inference_steps=4, guidance_scale=0.0, generator=gen).images[0]
        else:
            use_ipa = ref_face_path is not None
            pipe = _use(f"img:realvis:{use_ipa}", lambda: _load_realvis(use_ipa))
            is_cartoon = any(k in style_name.lower() for k in ["cartoon", "pixar", "anime"])
            default_neg = "blurry, deformed hands, extra fingers, watermark, low quality" if is_cartoon else "plastic skin, airbrushed, cgi, 3d render, cartoon, deformed face, extra fingers, blurry, watermark, text"
            neg = (negative_prompt or "").strip() or default_neg
            kw = dict(prompt=full_prompt, negative_prompt=neg, width=w, height=h, num_inference_steps=int(steps), guidance_scale=5.5, generator=gen)
            if use_ipa and hasattr(pipe, "set_ip_adapter_scale"):
                pipe.set_ip_adapter_scale(float(face_strength))
                kw["ip_adapter_image"] = Image.open(ref_face_path).convert("RGB")
            img = pipe(**kw).images[0]

        out = os.path.join(HUB, SUBFOLDERS["images"], f"img_{_ts()}.png")
        img.save(out)
        path, note = save_and_sync(out, "images")
        return path, path, note
    except Exception:
        return None, None, _err()

def batch_generate_scenes(scenes_text, my_idea, style_name, aspect, model_choice, face_upload, saved_face, face_strength):
    try:
        lines = [l.strip() for l in (scenes_text or "").splitlines() if l.strip()]
        if not lines:
            return [], "❌ No scene lines found."
        gallery, notes = [], []
        default_steps = 4 if ("Lightning" in model_choice or "schnell" in model_choice) else 25
        for idx, line in enumerate(lines[:10]):
            p, _, note = generate_image(line, my_idea, style_name, aspect, model_choice, face_upload, saved_face, face_strength, "", default_steps, -1)
            if p:
                gallery.append(p); notes.append(f"Scene {idx+1}: {note}")
            else:
                notes.append(f"Scene {idx+1} error: {note}")
        return gallery, "\n".join(notes)
    except Exception:
        return [], _err()

def remove_or_replace_bg(img_in, mode, bg_color_hex, new_bg_img):
    try:
        if img_in is None:
            return None, "❌ Upload an image first."
        from rembg import remove
        src = img_in if isinstance(img_in, str) else img_in.name
        fg = remove(Image.open(src).convert("RGBA"))
        if mode == "Transparent PNG (No Background)":
            out = os.path.join(HUB, SUBFOLDERS["images"], f"nobg_{_ts()}.png"); fg.save(out)
        elif mode == "Custom Image Background" and new_bg_img is not None:
            bg_src = new_bg_img if isinstance(new_bg_img, str) else new_bg_img.name
            bg = Image.open(bg_src).convert("RGBA").resize(fg.size)
            out = os.path.join(HUB, SUBFOLDERS["images"], f"newbg_{_ts()}.png"); Image.alpha_composite(bg, fg).convert("RGB").save(out)
        else:
            bg = Image.new("RGBA", fg.size, bg_color_hex or "#0f172a")
            out = os.path.join(HUB, SUBFOLDERS["images"], f"solidbg_{_ts()}.png"); Image.alpha_composite(bg, fg).convert("RGB").save(out)
        path, note = save_and_sync(out, "images")
        return path, note
    except Exception:
        return None, _err()

def upscale_4k_enhance(img_in, scale_factor, sharpness, contrast):
    try:
        if img_in is None:
            return None, "❌ Upload an image to upscale."
        src = img_in if isinstance(img_in, str) else img_in.name
        im = Image.open(src).convert("RGB")
        im = im.resize((int(im.width * scale_factor), int(im.height * scale_factor)), Image.Resampling.LANCZOS)
        im = im.filter(ImageFilter.UnsharpMask(radius=1.5, percent=int(sharpness * 100), threshold=2))
        im = ImageEnhance.Contrast(im).enhance(float(contrast))
        out = os.path.join(HUB, SUBFOLDERS["images"], f"upscaled_{_ts()}.png"); im.save(out, quality=98)
        path, note = save_and_sync(out, "images")
        return path, f"🔍 Upscaled to {im.width}x{im.height}! {note}"
    except Exception:
        return None, _err()

def make_viral_thumbnail(img_in, top_text, bottom_text, text_color, add_border):
    try:
        if img_in is None:
            return None, "❌ Upload a base image first."
        src = img_in if isinstance(img_in, str) else img_in.name
        im = Image.open(src).convert("RGB")
        w, h = im.size
        draw = ImageDraw.Draw(im)
        f_path = next((p for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"] if os.path.exists(p)), None)
        font = ImageFont.truetype(f_path, max(36, int(w * 0.075))) if f_path else ImageFont.load_default()
        def draw_outlined(text, y_pos, fill_col):
            if not (text or "").strip():
                return
            bbox = draw.textbbox((0, 0), text, font=font)
            x = max(20, (w - (bbox[2] - bbox[0])) // 2)
            for dx in range(-4, 5):
                for dy in range(-4, 5):
                    draw.text((x + dx, y_pos + dy), text, font=font, fill="#000000")
            draw.text((x, y_pos), text, font=font, fill=fill_col)
        draw_outlined((top_text or "").strip(), int(h * 0.06), "#FFFFFF")
        draw_outlined((bottom_text or "").strip(), int(h * 0.80), text_color or "#FACC15")
        if add_border:
            draw.rectangle([0, 0, w - 1, h - 1], outline=text_color or "#FACC15", width=max(8, int(w * 0.012)))
        out = os.path.join(HUB, SUBFOLDERS["images"], f"thumb_{_ts()}.png"); im.save(out)
        path, note = save_and_sync(out, "images")
        return path, f"🖼️ Thumbnail ready! {note}"
    except Exception:
        return None, _err()

def _load_qwen_vl():
    _ensure_model_from_drive("Qwen/Qwen2.5-VL-7B-Instruct")
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct", torch_dtype=torch.float16, device_map="auto", token=None)
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct", token=None)
    return processor, model

def reverse_engineer_prompt(ref_img, custom_goal):
    try:
        if ref_img is None:
            return "❌ Upload a reference image first."
        from qwen_vl_utils import process_vision_info
        src = ref_img if isinstance(ref_img, str) else ref_img.name
        processor, model = _use("vision:qwen_vl", _load_qwen_vl)
        instruction = f"Describe this image in rich visual detail for AI generation. Twist/goal: {custom_goal or 'keep exact mood and style'}. Output ONLY the prompt."
        messages = [{"role": "user", "content": [{"type": "image", "image": src}, {"type": "text", "text": instruction}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen_ids = model.generate(**inputs, max_new_tokens=350)
        trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, gen_ids)]
        return processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
    except Exception:
        return _err()

# ------------------------------------------------------------------ STUDIO 02 VIDEO, LIP-SYNC & AUTO-EDITOR PRO
VIDEO_ENGINES = [
    "THUDM/CogVideoX-2b (Heavy Cinema & Smooth Cartoon Motion)",
    "cerspense/zeroscope_v2_576w (Fast & Crisp Reels / Scene Motion)",
]
VIDEO_STYLES = {
    "Cinematic Photorealistic Motion": "cinematic high quality, smooth realistic camera motion, natural lighting, sharp focus",
    "🧸 3D Pixar / Disney Cartoon Video": "3D Pixar Disney cartoon animation, vibrant colorful 3D character animation, smooth expressive movement, studio lighting",
    "📚 2D Cartoon / Kids Story Animation": "colorful 2D animated cartoon video, smooth character motion, vibrant storybook art style",
    "🎌 Anime Action / Emotional Scene": "high-quality modern anime animation, dynamic wind and lighting motion, crisp anime lineart",
    "Custom Style (Use My Own Prompt Only)": "",
}

def _load_zeroscope_t2v():
    _ensure_model_from_drive("cerspense/zeroscope_v2_576w")
    from diffusers import DiffusionPipeline
    pipe = DiffusionPipeline.from_pretrained("cerspense/zeroscope_v2_576w", torch_dtype=torch.float16, token=None)
    pipe.enable_model_cpu_offload()
    return pipe

def _load_cogvideox():
    _ensure_model_from_drive("THUDM/CogVideoX-2b")
    from diffusers import CogVideoXPipeline
    pipe = CogVideoXPipeline.from_pretrained("THUDM/CogVideoX-2b", torch_dtype=torch.float16, token=None)
    pipe.enable_model_cpu_offload(); pipe.vae.enable_slicing(); pipe.vae.enable_tiling()
    return pipe

def _load_svd_i2v():
    _ensure_model_from_drive("stabilityai/stable-video-diffusion-img2vid-xt")
    from diffusers import StableVideoDiffusionPipeline
    pipe = StableVideoDiffusionPipeline.from_pretrained("stabilityai/stable-video-diffusion-img2vid-xt", torch_dtype=torch.float16, variant="fp16", token=None)
    pipe.enable_model_cpu_offload()
    return pipe

def generate_text_to_video(prompt, my_idea, vid_engine, vid_style, aspect_v, num_frames, steps):
    try:
        from diffusers.utils import export_to_video
        full_prompt = ", ".join([p for p in [(prompt or "").strip(), (my_idea or "").strip(), VIDEO_STYLES.get(vid_style, "")] if p])
        if not full_prompt:
            return None, "❌ Enter a Video Prompt or Idea."
        if "CogVideoX" in vid_engine:
            pipe = _use("vid:cogvideox", _load_cogvideox)
            frames = pipe(prompt=full_prompt, num_videos_per_prompt=1, num_inference_steps=max(20, int(steps)), num_frames=49, guidance_scale=6.0).frames[0]
            out = os.path.join(HUB, SUBFOLDERS["raw_videos"], f"cogvid_{_ts()}.mp4"); export_to_video(frames, out, fps=8)
        else:
            w, h = (320, 576) if "9:16" in aspect_v else (576, 320)
            pipe = _use("vid:zeroscope", _load_zeroscope_t2v)
            frames = pipe(prompt=full_prompt, negative_prompt="blurry, distorted, jittery, watermark", height=h, width=w, num_frames=min(36, int(num_frames)), num_inference_steps=int(steps), guidance_scale=7.5).frames[0]
            out = os.path.join(HUB, SUBFOLDERS["raw_videos"], f"zscope_{_ts()}.mp4"); export_to_video(frames, out, fps=12)
        path, note = save_and_sync(out, "raw_videos")
        return path, note
    except Exception:
        return None, _err()

def generate_image_to_video(init_img, motion_bucket, fps_val, noise_aug, smooth_60fps):
    try:
        from diffusers.utils import export_to_video
        if init_img is None:
            return None, "❌ Upload an image first."
        src = init_img if isinstance(init_img, str) else init_img.name
        im = Image.open(src).convert("RGB").resize((576, 1024) if Image.open(src).height > Image.open(src).width else (1024, 576))
        pipe = _use("vid:svd", _load_svd_i2v)
        frames = pipe(im, decode_chunk_size=4, motion_bucket_id=int(motion_bucket), noise_aug_strength=float(noise_aug), num_frames=25).frames[0]
        raw_out = os.path.join(HUB, SUBFOLDERS["raw_videos"], f"_i2v_raw_{_ts()}.mp4")
        out = os.path.join(HUB, SUBFOLDERS["raw_videos"], f"i2v_{_ts()}.mp4")
        export_to_video(frames, raw_out, fps=int(fps_val))
        if smooth_60fps:
            subprocess.run(["ffmpeg", "-y", "-i", raw_out, "-vf", "minterpolate=fps=60:mi_mode=blend", "-c:v", "libx264", "-pix_fmt", "yuv420p", out], check=True, capture_output=True)
            os.remove(raw_out)
        else:
            shutil.move(raw_out, out)
        path, note = save_and_sync(out, "raw_videos")
        return path, note
    except Exception:
        return None, _err()

def generate_lipsync_video(face_img, saved_face, voice_upload, saved_voice):
    try:
        ref_face = (face_img if isinstance(face_img, str) else face_img.name) if face_img is not None else (os.path.join(HUB, SUBFOLDERS["faces"], saved_face) if saved_face and saved_face != "None" else None)
        ref_audio = (voice_upload if isinstance(voice_upload, str) else voice_upload.name) if voice_upload is not None else (os.path.join(HUB, SUBFOLDERS["voices"], saved_voice) if saved_voice and saved_voice != "None" else None)
        if not ref_face or not ref_audio or not os.path.exists(ref_face) or not os.path.exists(ref_audio):
            return None, "❌ Provide both a Face image and Voiceover audio."
        _ensure_model_from_drive("numz/wav2lip_studio")
        w2l_dir = "/kaggle/working/Wav2Lip" if os.path.isdir("/kaggle/working") else os.path.abspath("Wav2Lip")
        ckpts = glob.glob(os.path.join(HUB, SUBFOLDERS["cache"], "**", "*wav2lip*.pth"), recursive=True)
        out = os.path.join(HUB, SUBFOLDERS["raw_videos"], f"talking_{_ts()}.mp4")
        if ckpts and not os.path.exists(w2l_dir):
            subprocess.run(["git", "clone", "-q", "https://github.com/Rudrabha/Wav2Lip.git", w2l_dir], check=False)
        if ckpts and os.path.exists(os.path.join(w2l_dir, "inference.py")):
            r = subprocess.run(["python", os.path.join(w2l_dir, "inference.py"), "--checkpoint_path", ckpts[0], "--face", ref_face, "--audio", ref_audio, "--outfile", out], capture_output=True, text=True)
            if r.returncode == 0 and os.path.exists(out):
                path, note = save_and_sync(out, "raw_videos")
                return path, f"🗣️ Lip-sync video ready! {note}"
        subprocess.run(["ffmpeg", "-y", "-loop", "1", "-i", ref_face, "-i", ref_audio, "-vf", "scale=720:1280:force_original_aspect_ratio=decrease,pad=720:1280:(ow-iw)/2:(oh-ih)/2", "-c:v", "libx264", "-tune", "stillimage", "-c:a", "aac", "-b:a", "192k", "-pix_fmt", "yuv420p", "-shortest", out], check=True, capture_output=True)
        path, note = save_and_sync(out, "raw_videos")
        return path, f"🗣️ Talking character video ready! {note}"
    except Exception:
        return None, _err()

def _transcribe_srt(audio_path, srt_path, viral_short_phrases=True):
    from faster_whisper import WhisperModel
    device = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
    model = WhisperModel("small", device=device, compute_type="float16" if device == "cuda" else "int8")
    segments, _ = model.transcribe(audio_path, word_timestamps=viral_short_phrases)
    def fmt(t):
        h = int(t // 3600); m = int((t % 3600) // 60); s = int(t % 60); ms = int((t - int(t)) * 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
    idx = 1
    with open(srt_path, "w", encoding="utf-8") as f:
        for seg in segments:
            if viral_short_phrases and getattr(seg, "words", None):
                words = list(seg.words)
                for i in range(0, len(words), 3):
                    chunk = words[i:i + 3]
                    txt = " ".join(w.word.strip() for w in chunk).strip()
                    if txt:
                        f.write(f"{idx}\n{fmt(chunk[0].start)} --> {fmt(chunk[-1].end)}\n{txt}\n\n"); idx += 1
            else:
                f.write(f"{idx}\n{fmt(seg.start)} --> {fmt(seg.end)}\n{seg.text.strip()}\n\n"); idx += 1

def assemble_final_video(selected_images, selected_videos, uploaded_media, saved_voice, uploaded_voice, saved_music, uploaded_music, bgm_volume, aspect_out, ken_burns, burn_subs):
    try:
        from moviepy.editor import ImageClip, VideoFileClip, AudioFileClip, CompositeAudioClip, concatenate_videoclips, concatenate_audioclips
        voice_path = (uploaded_voice if isinstance(uploaded_voice, str) else uploaded_voice.name) if uploaded_voice is not None else (os.path.join(HUB, SUBFOLDERS["voices"], saved_voice) if saved_voice and saved_voice != "None" else None)
        music_path = (uploaded_music if isinstance(uploaded_music, str) else uploaded_music.name) if uploaded_music is not None else (os.path.join(HUB, SUBFOLDERS["music"], saved_music) if saved_music and saved_music != "None" else None)

        media_paths = []
        for fn in (selected_videos or []):
            p = os.path.join(HUB, SUBFOLDERS["raw_videos"], fn)
            if os.path.exists(p): media_paths.append(("vid", p))
        for fn in (selected_images or []):
            p = os.path.join(HUB, SUBFOLDERS["images"], fn)
            if os.path.exists(p): media_paths.append(("img", p))
        for fobj in (uploaded_media or []):
            p = fobj if isinstance(fobj, str) else fobj.name
            media_paths.append(("vid" if p.lower().endswith((".mp4", ".mov", ".mkv", ".webm")) else "img", p))
        if not media_paths:
            return None, "❌ Select at least 1 image or video clip."

        target_w, target_h = (1080, 1920) if "9:16" in aspect_out else (1920, 1080)
        audio_tracks, total_dur = [], 0.0
        if voice_path and os.path.exists(voice_path):
            vc = AudioFileClip(voice_path); audio_tracks.append(vc); total_dur = max(total_dur, vc.duration)
        if music_path and os.path.exists(music_path):
            mc = AudioFileClip(music_path).volumex(float(bgm_volume) * (0.75 if audio_tracks else 1.0))
            if total_dur > 0:
                if mc.duration < total_dur:
                    mc = concatenate_audioclips([mc] * (int(total_dur // mc.duration) + 1))
                mc = mc.subclip(0, total_dur)
            else:
                total_dur = mc.duration
            audio_tracks.append(mc)
        if total_dur <= 0:
            total_dur = len(media_paths) * 4.0

        per_clip_dur = max(2.0, total_dur / len(media_paths))
        clips = []
        for idx, (kind, p) in enumerate(media_paths):
            if kind == "vid":
                c = VideoFileClip(p).without_audio()
                if c.duration < per_clip_dur:
                    c = concatenate_videoclips([c] * (int(per_clip_dur // c.duration) + 1))
                c = c.subclip(0, per_clip_dur).resize(newsize=(target_w, target_h))
            else:
                c = ImageClip(p).set_duration(per_clip_dur).resize(newsize=(target_w, target_h))
                if ken_burns:
                    d = 1 if idx % 2 == 0 else -1
                    c = c.resize(lambda t, d=d, dur=per_clip_dur: 1.0 + 0.08 * (t / dur) if d == 1 else 1.08 - 0.08 * (t / dur))
            clips.append(c)

        video = concatenate_videoclips(clips, method="compose").subclip(0, total_dur)
        if audio_tracks:
            video = video.set_audio(CompositeAudioClip(audio_tracks))
        raw_out = os.path.join(HUB, SUBFOLDERS["exports"], f"_raw_{_ts()}.mp4")
        final_out = os.path.join(HUB, SUBFOLDERS["exports"], f"STUDIO03_FINAL_{_ts()}.mp4")
        video.write_videofile(raw_out, fps=24, codec="libx264", audio_codec="aac", verbose=False, logger=None)
        if burn_subs and voice_path and os.path.exists(voice_path):
            srt_path = os.path.join(HUB, SUBFOLDERS["exports"], f"_subs_{_ts()}.srt")
            _transcribe_srt(voice_path, srt_path, True)
            style_str = "FontName=DejaVu Sans,FontSize=22,Bold=1,PrimaryColour=&H0000FFFF,OutlineColour=&H00000000,BorderStyle=1,Outline=2,Shadow=1,Alignment=2,MarginV=85"
            subprocess.run(["ffmpeg", "-y", "-i", raw_out, "-vf", f"subtitles={srt_path}:force_style='{style_str}'", "-c:a", "copy", final_out], check=True, capture_output=True)
            os.remove(raw_out); os.remove(srt_path)
        else:
            shutil.move(raw_out, final_out)
        path, note = save_and_sync(final_out, "exports")
        return path, f"🎬 Studio 03 Video Ready! {note}"
    except Exception:
        return None, _err()

# ------------------------------------------------------------------ UI & Resilient Auto-Tunnel Launcher
CSS = """
:root, .dark, body, gradio-app, .gradio-container {
  --body-background-fill:#090b10; --background-fill-primary:#111622; --background-fill-secondary:#111622;
  --block-background-fill:#111622; --input-background-fill:#182030; --body-text-color:#f8fafc;
  --block-label-text-color:#fbbf24; --block-title-text-color:#fbbf24; --border-color-primary:#243049;
  --color-accent:#f59e0b; --button-primary-background-fill:#f59e0b; --button-primary-text-color:#000000;
  --button-secondary-background-fill:#182030; --button-secondary-text-color:#f8fafc;
  background:#090b10 !important; color:#f8fafc !important;
}
.gradio-container input[type="checkbox"], .gradio-container input[type="radio"] {
  appearance: auto !important; -webkit-appearance: checkbox !important;
  accent-color:#f59e0b !important; width:18px !important; height:18px !important;
}
#hdr h1 { color:#fbbf24 !important; margin:0; }
"""

def build_ui():
    theme = gr.themes.Base(primary_hue="amber", neutral_hue="slate")
    import inspect
    kw = {"title": "AI Studio 03 — Unified Master Hub"}
    if "css" in inspect.signature(gr.Blocks.__init__).parameters:
        kw.update(theme=theme, css=CSS)
    with gr.Blocks(**kw) as demo:
        with gr.Row(elem_id="hdr"):
            gr.Markdown("# 🚀 AI Studio 03 — Unified Master Hub\nAll Studio 01 & Studio 02 tools in one place: Scripts & Voice + 4 Image/Cartoon Engines + Face Lock + BG/4K/Thumbnail/Vision + 3 Video/Lip-Sync Engines + Viral Auto-Editor.")
            with gr.Column(scale=0, min_width=320):
                vram_btn = gr.Button("🧹 Clear VRAM & Temp Cache", variant="secondary")
                gpu_box = gr.Textbox(value=gpu_status(), show_label=False, interactive=False)
        banner = gr.Textbox(value=drive_status(), show_label=False, interactive=False)
        vram_btn.click(clear_vram_and_disk, None, gpu_box)

        with gr.Accordion("☁️ Google Drive Sync & Disk-Safe Model Cache (19.5GB Safe + File-by-File Stream)", open=False):
            secrets = gr.File(label="client_secrets.json", file_types=[".json"])
            s1 = gr.Button("Step 1: Generate Google Sign-In Link", variant="primary")
            link = gr.Markdown()
            code = gr.Textbox(label="Step 2: Paste Verification Code")
            s2 = gr.Button("Connect & Sync Drive Hub", variant="primary")
            dmsg = gr.Textbox(label="Drive status", interactive=False)
            s1.click(drive_step1, secrets, link)

            with gr.Row():
                hf_tok_box = gr.Textbox(label="Optional HF Token (only for gated FLUX models)", type="password")
                hf_tok_btn = gr.Button("🔐 Apply HF Token", variant="secondary")
            hf_tok_st = gr.Textbox(value="⚪ Public models use token=None automatically.", show_label=False, interactive=False)
            hf_tok_btn.click(set_hf_token, hf_tok_box, hf_tok_st)

            model_picker = gr.CheckboxGroup(choices=ALL_STUDIO3_MODELS, label="Pick Models to Stream/Cache to Drive (Disk-Safe)")
            with gr.Row():
                dl_btn = gr.Button("⬇️ Cache / Stream Selected Models", variant="primary")
                ref_hub_btn = gr.Button("♻️ Refresh All Hub Files", variant="secondary")
            dl_msg = gr.Textbox(label="Cache & Hub Status", interactive=False, lines=5)
            dl_btn.click(download_models_list, [model_picker, hf_tok_box], dl_msg)

        with gr.Tabs():
            with gr.Tab("✍️ Script, Hooks & Voice Hub (Studio 01)"):
                with gr.Row():
                    sc_topic = gr.Textbox(label="Topic / Story Idea", placeholder="e.g. Mystery of Indian temples or 3D Cartoon moral story...")
                    sc_lang = gr.Dropdown(["Hinglish / Hindi", "English"], value="Hinglish / Hindi", label="Language")
                    sc_aud = gr.Textbox(label="Target Audience", value="Reels, Shorts & Creators")
                    sc_tone = gr.Textbox(label="Style / Tone", value="High-Retention Storytelling")
                    sc_num = gr.Slider(3, 10, value=5, step=1, label="Scenes")
                sc_btn = gr.Button("📜 Generate Script, Hooks & Captions", variant="primary")
                with gr.Row():
                    sc_out = gr.Textbox(label="Generated Script", lines=8)
                    sc_hooks = gr.Textbox(label="Viral Hooks", lines=4)
                    sc_caps = gr.Textbox(label="Caption & Hashtags", lines=4)
                sc_status = gr.Textbox(label="Script Status", interactive=False)

                gr.Markdown("### 🎙️ Voiceover & Reference Voice Hub")
                with gr.Row():
                    tts_text = gr.Textbox(label="Narration Text", lines=2)
                    tts_voice = gr.Dropdown(["hi-IN-MadhurNeural", "hi-IN-SwaraNeural", "en-IN-NeerjaNeural", "en-US-GuyNeural"], value="hi-IN-MadhurNeural", label="Voice")
                    tts_rate = gr.Textbox(label="Speed", value="+0%")
                    tts_pitch = gr.Textbox(label="Pitch", value="+0Hz")
                tts_btn = gr.Button("🎙️ Generate Voiceover", variant="primary")
                tts_out = gr.Audio(label="Generated Voiceover", type="filepath")
                tts_msg = gr.Textbox(label="Voice Status", interactive=False)

                with gr.Row():
                    rv_up = gr.Audio(label="Upload Reference Voice Sample", type="filepath")
                    rv_name = gr.Textbox(label="Reference Voice Label", value="Creator_Voice")
                    rv_btn = gr.Button("💾 Save Reference Voice", variant="secondary")
                    rv_saved = gr.Dropdown(choices=list_hub_files("ref_voices"), value="None", label="Saved Reference Voices")
                rv_msg = gr.Textbox(label="Reference Voice Status", interactive=False)

            with gr.Tab("🎨 Image & Cartoon Studio (Studio 02)"):
                with gr.Row():
                    face_upload = gr.Image(label="Upload Face for Lock", type="filepath")
                    with gr.Column():
                        face_name = gr.Textbox(label="Face Label", value="Main_Influencer")
                        save_face_btn = gr.Button("💾 Save Face to Hub", variant="secondary")
                        saved_face = gr.Dropdown(choices=list_hub_files("faces"), value="None", label="Saved Faces")
                        face_strength = gr.Slider(0.2, 1.0, value=0.65, step=0.05, label="Face Lock Strength")
                face_msg = gr.Textbox(label="Face Status", interactive=False)

                with gr.Row():
                    img_model = gr.Dropdown(IMAGE_MODELS, value=IMAGE_MODELS[0], label="Image / Cartoon Engine")
                    img_style = gr.Dropdown(list(IMAGE_STYLES), value=list(IMAGE_STYLES)[0], label="Style Preset")
                    img_aspect = gr.Dropdown(list(ASPECT_RATIOS), value=list(ASPECT_RATIOS)[0], label="Aspect Ratio")
                img_prompt = gr.Textbox(label="Scene Prompt", lines=2)
                img_idea = gr.Textbox(label="💡 Extra Visual / Outfit / Cartoon Idea", lines=2)
                with gr.Row():
                    img_neg = gr.Textbox(label="Negative Prompt", value="")
                    img_steps = gr.Slider(4, 40, value=25, step=1, label="Steps")
                    img_seed = gr.Number(value=-1, label="Seed (-1 = Random)")
                gen_img_btn = gr.Button("🎨 Generate Image / Cartoon", variant="primary")
                with gr.Row():
                    out_img = gr.Image(label="Output Image", type="filepath")
                    out_img_file = gr.File(label="Download Image")
                img_status = gr.Textbox(label="Image Status", interactive=False)

                with gr.Row():
                    script_picker = gr.Dropdown(choices=list_hub_files("scripts"), value="None", label="Pick Script")
                    load_scenes_btn = gr.Button("📥 Load Script Scenes", variant="secondary")
                scenes_box = gr.Textbox(label="Scenes (1 per line)", lines=4)
                batch_img_btn = gr.Button("🚀 Batch Generate Scenes", variant="primary")
                scenes_gallery = gr.Gallery(label="Batch Gallery", columns=3)
                batch_img_status = gr.Textbox(label="Batch Status", interactive=False)

            with gr.Tab("🖌️ BG Remover, 4K Upscaler, Thumbnail & Vision"):
                edit_in = gr.Image(label="Input Image", type="filepath")
                with gr.Row():
                    with gr.Column():
                        bg_mode = gr.Dropdown(["Transparent PNG (No Background)", "Solid Color Background", "Custom Image Background"], value="Transparent PNG (No Background)", label="BG Mode")
                        bg_color = gr.Textbox(label="BG Hex", value="#0f172a")
                        new_bg_up = gr.Image(label="Custom BG Image", type="filepath")
                        bg_btn = gr.Button("✂️ Apply BG Tool", variant="primary")
                    with gr.Column():
                        up_scale = gr.Slider(1.5, 4.0, value=2.0, step=0.5, label="Upscale Factor")
                        up_sharp = gr.Slider(0.2, 2.0, value=1.0, step=0.1, label="Sharpness")
                        up_contrast = gr.Slider(0.8, 1.4, value=1.08, step=0.02, label="Contrast")
                        up_btn = gr.Button("🔍 4K Upscale", variant="primary")
                    with gr.Column():
                        th_top = gr.Textbox(label="Top Text")
                        th_bot = gr.Textbox(label="Bottom Text")
                        th_col = gr.Textbox(label="Accent Hex", value="#FACC15")
                        th_border = gr.Checkbox(value=True, label="Border")
                        th_btn = gr.Button("🖼️ Make Thumbnail", variant="primary")
                edit_out = gr.Image(label="Edited Output", type="filepath")
                edit_msg = gr.Textbox(label="Editor Status", interactive=False)

                with gr.Row():
                    vis_img = gr.Image(label="Vision Reference Image", type="filepath")
                    with gr.Column():
                        vis_goal = gr.Textbox(label="Adaptation Goal")
                        vis_btn = gr.Button("👁️ Clone Prompt (Qwen2.5-VL)", variant="primary")
                        vis_out = gr.Textbox(label="Cloned Prompt", lines=3)

            with gr.Tab("🎬 Video, Animation & Lip-Sync (Studio 02)"):
                with gr.Tab("Text-to-Video"):
                    t2v_prompt = gr.Textbox(label="Video Prompt", lines=2)
                    t2v_idea = gr.Textbox(label="💡 Motion / Camera Idea", lines=2)
                    with gr.Row():
                        t2v_engine = gr.Dropdown(VIDEO_ENGINES, value=VIDEO_ENGINES[0], label="Video Engine")
                        t2v_style = gr.Dropdown(list(VIDEO_STYLES), value=list(VIDEO_STYLES)[0], label="Style")
                    with gr.Row():
                        t2v_aspect = gr.Dropdown(["9:16 Vertical (Reels / Shorts)", "16:9 Horizontal (YouTube)"], value="9:16 Vertical (Reels / Shorts)", label="Ratio")
                        t2v_frames = gr.Slider(16, 36, value=24, step=4, label="Frames")
                        t2v_steps = gr.Slider(15, 40, value=25, step=1, label="Steps")
                    t2v_btn = gr.Button("🎬 Generate Video", variant="primary")
                    t2v_out = gr.Video(label="Video Output"); t2v_msg = gr.Textbox(label="Status", interactive=False)

                with gr.Tab("Image-to-Video (60fps)"):
                    i2v_input = gr.Image(label="Image to Animate", type="filepath")
                    with gr.Row():
                        i2v_motion = gr.Slider(40, 220, value=127, step=5, label="Motion")
                        i2v_fps = gr.Slider(6, 24, value=10, step=1, label="FPS")
                        i2v_noise = gr.Slider(0.01, 0.10, value=0.02, step=0.01, label="Noise Aug")
                        i2v_60fps = gr.Checkbox(value=True, label="60fps Smooth")
                    i2v_btn = gr.Button("🎞️ Animate Image", variant="primary")
                    i2v_out = gr.Video(label="Animated Output"); i2v_msg = gr.Textbox(label="Status", interactive=False)

                with gr.Tab("Talking / Lip-Sync"):
                    with gr.Row():
                        ls_face_up = gr.Image(label="Face Image", type="filepath")
                        ls_face_saved = gr.Dropdown(choices=list_hub_files("faces"), value="None", label="Saved Face")
                    with gr.Row():
                        ls_voice_up = gr.Audio(label="Voice Audio", type="filepath")
                        ls_voice_saved = gr.Dropdown(choices=list_hub_files("voices"), value="None", label="Saved Voice")
                    ls_btn = gr.Button("🗣️ Generate Talking Video", variant="primary")
                    ls_out = gr.Video(label="Talking Output"); ls_msg = gr.Textbox(label="Status", interactive=False)

            with gr.Tab("🎞️ Viral Auto-Editor Pro"):
                with gr.Row():
                    asm_imgs = gr.CheckboxGroup(choices=[f for f in list_hub_files("images") if f != "None"], label="Images")
                    asm_vids = gr.CheckboxGroup(choices=[f for f in list_hub_files("raw_videos") if f != "None"], label="Videos")
                asm_up_media = gr.File(label="Upload Extra Media", file_count="multiple")
                with gr.Row():
                    asm_voice_saved = gr.Dropdown(choices=list_hub_files("voices"), value="None", label="Saved Voice")
                    asm_voice_up = gr.Audio(label="Upload Voice", type="filepath")
                with gr.Row():
                    asm_music_saved = gr.Dropdown(choices=list_hub_files("music"), value="None", label="Saved BGM")
                    asm_music_up = gr.Audio(label="Upload BGM", type="filepath")
                with gr.Row():
                    asm_bgm_vol = gr.Slider(0.05, 0.60, value=0.22, step=0.05, label="BGM Volume")
                    asm_aspect = gr.Dropdown(["9:16 Vertical Reel / Short (1080x1920)", "16:9 Horizontal YouTube (1920x1080)"], value="9:16 Vertical Reel / Short (1080x1920)", label="Export Format")
                with gr.Row():
                    asm_ken_burns = gr.Checkbox(value=True, label="Ken Burns Zoom")
                    asm_subs = gr.Checkbox(value=True, label="Auto Captions")
                asm_btn = gr.Button("🚀 Render Final Video", variant="primary")
                asm_out = gr.Video(label="Final Video"); asm_msg = gr.Textbox(label="Export Status", interactive=False)

        s2.click(drive_step2, code, [dmsg, banner, saved_face, rv_saved, script_picker, asm_voice_saved, asm_music_saved])
        ref_hub_btn.click(refresh_all_hub_assets, None, [dl_msg, saved_face, rv_saved, script_picker, asm_voice_saved, asm_music_saved, asm_imgs, asm_vids])
        sc_btn.click(generate_script_pack, [sc_topic, sc_lang, sc_aud, sc_tone, sc_num], [sc_out, sc_hooks, sc_caps, sc_status, script_picker])
        tts_btn.click(synthesize_voiceover, [tts_text, tts_voice, tts_rate, tts_pitch], [tts_out, tts_msg])
        rv_btn.click(save_reference_voice, [rv_up, rv_name], [rv_msg, rv_saved])
        save_face_btn.click(save_reference_face, [face_upload, face_name], [face_msg, saved_face])
        gen_img_btn.click(generate_image, [img_prompt, img_idea, img_style, img_aspect, img_model, face_upload, saved_face, face_strength, img_neg, img_steps, img_seed], [out_img, out_img_file, img_status])
        load_scenes_btn.click(load_script_scenes, script_picker, scenes_box)
        batch_img_btn.click(batch_generate_scenes, [scenes_box, img_idea, img_style, img_aspect, img_model, face_upload, saved_face, face_strength], [scenes_gallery, batch_img_status])
        bg_btn.click(remove_or_replace_bg, [edit_in, bg_mode, bg_color, new_bg_up], [edit_out, edit_msg])
        up_btn.click(upscale_4k_enhance, [edit_in, up_scale, up_sharp, up_contrast], [edit_out, edit_msg])
        th_btn.click(make_viral_thumbnail, [edit_in, th_top, th_bot, th_col, th_border], [edit_out, edit_msg])
        vis_btn.click(reverse_engineer_prompt, [vis_img, vis_goal], vis_out)
        t2v_btn.click(generate_text_to_video, [t2v_prompt, t2v_idea, t2v_engine, t2v_style, t2v_aspect, t2v_frames, t2v_steps], [t2v_out, t2v_msg])
        i2v_btn.click(generate_image_to_video, [i2v_input, i2v_motion, i2v_fps, i2v_noise, i2v_60fps], [i2v_out, i2v_msg])
        ls_btn.click(generate_lipsync_video, [ls_face_up, ls_face_saved, ls_voice_up, ls_voice_saved], [ls_out, ls_msg])
        asm_btn.click(assemble_final_video, [asm_imgs, asm_vids, asm_up_media, asm_voice_saved, asm_voice_up, asm_music_saved, asm_music_up, asm_bgm_vol, asm_aspect, asm_ken_burns, asm_subs], [asm_out, asm_msg])

    return demo

def _start_cloudflare_tunnel(port=7860):
    try:
        cf_bin = shutil.which("cloudflared")
        if not cf_bin:
            cf_path = "/kaggle/working/cloudflared" if os.path.isdir("/kaggle/working") else os.path.abspath("cloudflared")
            if not os.path.exists(cf_path) or os.path.getsize(cf_path) < 1000000:
                subprocess.run(["wget", "-q", "-O", cf_path, "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"], timeout=30, check=False)
            if os.path.exists(cf_path) and os.path.getsize(cf_path) > 1000000:
                os.chmod(cf_path, 0o755)
                cf_bin = cf_path
        if cf_bin:
            proc = subprocess.Popen([cf_bin, "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            deadline = time.time() + 18
            while time.time() < deadline:
                line = proc.stdout.readline()
                if not line:
                    time.sleep(0.2); continue
                m = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", line)
                if m:
                    url = m.group(0)
                    print(f"\n🌐 STUDIO 03 NEW-TAB LINK: {url}\n", flush=True)
                    try:
                        from IPython.display import display, HTML
                        display(HTML(f'<div style="padding:14px;background:#182030;border:2px solid #f59e0b;border-radius:10px;"><b style="color:#fbbf24;font-size:16px;">🚀 AI Studio 03 Ready (New Tab):</b><br><a href="{url}" target="_blank" style="color:#38bdf8;font-size:18px;font-weight:bold;">{url}</a></div>'))
                    except Exception:
                        pass
                    return url
    except Exception:
        pass
    return None

def launch_studio03(share=True, debug=False, port=7860):
    demo = build_ui()
    try:
        return demo.launch(share=share, debug=debug, server_name="0.0.0.0", server_port=port, prevent_thread_lock=True)
    except Exception:
        demo.launch(share=False, debug=debug, server_name="0.0.0.0", server_port=port, prevent_thread_lock=True)
        _start_cloudflare_tunnel(port=port)
        return demo

if __name__ == "__main__":
    launch_studio03(share=True, debug=False, port=7860)
