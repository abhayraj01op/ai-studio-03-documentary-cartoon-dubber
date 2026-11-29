"""Studio 03 — Documentary, Face Video, Cartoon, Cloner & Dubber (Humanize & Real + 19.5GB Disk-Safe + Auto-Tunnel)."""
import os, gc, re, json, glob, shutil, traceback, subprocess, datetime, time, asyncio
import warnings
warnings.filterwarnings("ignore")

# Stability Guard 1: Disable Xet & hf_transfer background writers (prevents Kaggle 19.5GB disk RuntimeError)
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

# ------------------------------------------------------------------ Shared Master Hub Paths (Connects to existing Drive Cache!)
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

# Stability Guard 2: Token isolation — public models use token=None; gated FLUX uses optional UI token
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
    return "⚪ No token set. All 8 public models load from Drive / HF with token=None automatically."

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
    return "✅ Google Drive Sync: LIVE CONNECTED (AI_Studio_Master_Hub — All 10 Cached Models Ready)" if DRIVE["drive"] else "⚪ Google Drive Sync: Not connected (connect in Step 1 & 2 below to load your 10 cached models)"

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
        return f"🔗 [Click here to sign in with Google]({url})\n\nCopy the verification code after allowing access and paste it in Step 2.\n\n`{url}`"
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
        f"🔄 Hub refreshed! Pulled {pulled} assets. Faces: {len(faces)-1}, Scripts: {len(scripts)-1}, Voices: {len(voices)-1}, BGM: {len(music)-1}, Images: {len(images)-1}, Videos: {len(videos)-1}.",
        gr.update(choices=faces, value=faces[0]),
        gr.update(choices=faces, value=faces[0]),
        gr.update(choices=ref_voices, value=ref_voices[0]),
        gr.update(choices=scripts, value=scripts[0]),
        gr.update(choices=voices, value=voices[0]),
        gr.update(choices=voices, value=voices[0]),
        gr.update(choices=music, value=music[0]),
        gr.update(choices=[f for f in images if f != "None"]),
        gr.update(choices=[f for f in videos if f != "None"]),
    )

def drive_step2(code):
    try:
        from pydrive2.drive import GoogleDrive
        if DRIVE["gauth"] is None:
            return "❌ Run Step 1 first.", drive_status(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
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
            f"✅ Connected! Studio 03 Hub live on Drive. Synced {n} local files & pulled {pulled} assets.",
            drive_status(),
            gr.update(choices=faces, value=faces[0] if faces else "None"),
            gr.update(choices=faces, value=faces[0] if faces else "None"),
            gr.update(choices=ref_voices, value=ref_voices[0] if ref_voices else "None"),
            gr.update(choices=scripts, value=scripts[0] if scripts else "None"),
            gr.update(choices=voices, value=voices[0] if voices else "None"),
            gr.update(choices=voices, value=voices[0] if voices else "None"),
            gr.update(choices=music, value=music[0] if music else "None"),
        )
    except Exception:
        return _err(), drive_status(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update()

# ------------------------------------------------------------------ Stability Guard 3: Disk-Safe Model Cache (< 19.5GB)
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

def _resolve_local_snapshot_or_id(model_id):
    """Checks both direct Drive-cached folder (Cell 3 upload) and 'snap' subfolder before falling back to HF repo ID."""
    folder_name = "models--" + model_id.replace("/", "--")
    local_dir = os.path.join(HUB, SUBFOLDERS["cache"], "hub", folder_name)
    if os.path.isdir(local_dir) and os.path.exists(os.path.join(local_dir, "model_index.json")):
        return local_dir
    snap_dir = os.path.join(local_dir, "snap")
    if os.path.isdir(snap_dir) and os.path.exists(os.path.join(snap_dir, "model_index.json")):
        return snap_dir
    return model_id

ALL_STUDIO3_MODELS = [
    "SG161222/RealVisXL_V5.0",
    "black-forest-labs/FLUX.1-schnell",
    "black-forest-labs/FLUX.1-dev",
    "ByteDance/SDXL-Lightning",
    "h94/IP-Adapter",
    "THUDM/CogVideoX-2b",
    "cerspense/zeroscope_v2_576w",
    "stabilityai/stable-video-diffusion-img2vid-xt",
    "numz/wav2lip_studio",
    "Qwen/Qwen2.5-VL-7B-Instruct",
]

def verify_drive_models():
    if not DRIVE["drive"]:
        return "❌ Pehle upar Step 1 & Step 2 se Google Drive connect karein."
    hub_list = _list_children(DRIVE["ids"]["cache"])
    hub_f = next((f for f in hub_list if f["title"] == "hub"), None)
    if not hub_f:
        return "❌ Drive mein '99_model_cache/hub' folder nahi mila."
    folders = _list_children(hub_f["id"])
    found = {f["title"].replace("models--", "").replace("--", "/") for f in folders if f["mimeType"] == "application/vnd.google-apps.folder"}
    lines = [f"📦 Drive Cache Status ({len([m for m in ALL_STUDIO3_MODELS if m in found])}/10 Ready):"]
    for m in ALL_STUDIO3_MODELS:
        lines.append(f"  {'✅ READY' if m in found else '⚠️ NOT ON DRIVE'}  -->  {m}")
    return "\n".join(lines)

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

# ------------------------------------------------------------------ Humanize & Real Pipeline Helpers
def humanize_spoken_text(raw_text, add_pauses=True):
    txt = re.sub(r"\s+", " ", (raw_text or "").strip())
    if not txt:
        return ""
    if add_pauses:
        txt = re.sub(r"([.!?])\s+", r"\1 ... ", txt)
        for cue in ["dekho", "suniyega", "asli baat", "honestly", "actually", "sacchai yeh hai", "sabse badi baat", "ek minute"]:
            txt = re.sub(rf"\b({re.escape(cue)})\b", r"\1...", txt, flags=re.I)
        txt = re.sub(r"\.{4,}", "...", txt)
    return txt.strip()

def humanize_visual_prompt(base_prompt, extra_idea, style_hint, humanize_level="High (Raw Human / Real-World Feel)"):
    parts = [p.strip() for p in [base_prompt, extra_idea] if (p or "").strip()]
    joined = ", ".join(parts)
    if not joined:
        return ""
    if "High" in humanize_level:
        real_cues = "natural human expression, real-life candid moment, authentic imperfect detail, organic lighting, true-to-life skin/surface texture"
    elif "Balanced" in humanize_level:
        real_cues = "expressive lifelike character, natural lighting, clean detail"
    else:
        real_cues = ""
    return ", ".join([x for x in [joined, real_cues, (style_hint or "").strip()] if x])

# ------------------------------------------------------------------ Shared Model Loaders (Auto-pull from Drive)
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
    src = _resolve_local_snapshot_or_id("black-forest-labs/FLUX.1-schnell")
    from diffusers import FluxPipeline
    pipe = FluxPipeline.from_pretrained(src, torch_dtype=torch.bfloat16, token=_token_for("black-forest-labs/FLUX.1-schnell"))
    pipe.enable_sequential_cpu_offload()
    return pipe

def _load_flux_dev():
    _ensure_model_from_drive("black-forest-labs/FLUX.1-dev")
    src = _resolve_local_snapshot_or_id("black-forest-labs/FLUX.1-dev")
    from diffusers import FluxPipeline
    pipe = FluxPipeline.from_pretrained(src, torch_dtype=torch.bfloat16, token=_token_for("black-forest-labs/FLUX.1-dev"))
    pipe.enable_sequential_cpu_offload()
    return pipe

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

def _load_qwen_vl():
    _ensure_model_from_drive("Qwen/Qwen2.5-VL-7B-Instruct")
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct", torch_dtype=torch.float16, device_map="auto", token=None)
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct", token=None)
    return processor, model

# ------------------------------------------------------------------ Core Image, Audio, LipSync & Video Helpers
IMAGE_MODELS = [
    "SG161222/RealVisXL_V5.0 (Photorealistic + 3D Cartoon + Face Lock)",
    "black-forest-labs/FLUX.1-dev (Heavy Documentary & Cinema Detail)",
    "black-forest-labs/FLUX.1-schnell (Fast 4-8 Step Detail & Posters)",
    "ByteDance/SDXL-Lightning (Ultra-Fast 4-Step Storyboard)",
]

VIDEO_ENGINES = [
    "THUDM/CogVideoX-2b (Heavy Cinema & Smooth Cartoon Motion)",
    "cerspense/zeroscope_v2_576w (Fast & Crisp Reels / Scene Motion)",
]

ASPECT_RATIOS = {
    "9:16 Vertical (Reels / Shorts — 768x1344)": (768, 1344),
    "16:9 Horizontal (YouTube / Documentary — 1344x768)": (1344, 768),
    "1:1 Square (Instagram Post — 1024x1024)": (1024, 1024),
    "4:5 Portrait (Instagram Feed — 896x1152)": (896, 1152),
}

def _run_image_engine(full_prompt, aspect, model_choice, ref_face_path=None, face_strength=0.65, negative_prompt="", steps=25, seed=-1, is_cartoon=False):
    w, h = ASPECT_RATIOS[aspect]
    gen = torch.Generator(device="cpu").manual_seed(int(seed)) if (torch is not None and int(seed) >= 0) else None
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
        default_neg = "blurry, deformed hands, extra fingers, watermark, low quality" if is_cartoon else "plastic skin, waxy, airbrushed, fake cgi look, deformed face, extra fingers, blurry, watermark"
        neg = (negative_prompt or "").strip() or default_neg
        kw = dict(prompt=full_prompt, negative_prompt=neg, width=w, height=h, num_inference_steps=int(steps), guidance_scale=5.5, generator=gen)
        if use_ipa and hasattr(pipe, "set_ip_adapter_scale"):
            pipe.set_ip_adapter_scale(float(face_strength))
            kw["ip_adapter_image"] = Image.open(ref_face_path).convert("RGB")
        img = pipe(**kw).images[0]
    out = os.path.join(HUB, SUBFOLDERS["images"], f"img_{_ts()}.png")
    img.save(out)
    return save_and_sync(out, "images")

def _tts_to_file(text_in, voice_name, rate_str="-3%", pitch_str="-2Hz", add_pauses=True):
    txt = humanize_spoken_text(text_in, add_pauses=add_pauses)
    out_mp3 = os.path.join(HUB, SUBFOLDERS["voices"], f"voice_{_ts()}.mp3")
    import edge_tts
    async def _run():
        comm = edge_tts.Communicate(txt, voice=voice_name, rate=rate_str, pitch=pitch_str)
        await comm.save(out_mp3)
    asyncio.run(_run())
    return save_and_sync(out_mp3, "voices")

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

def _render_timeline_mp4(media_paths, voice_path=None, music_path=None, bgm_vol=0.20, aspect_out="16:9 Horizontal YouTube (1920x1080)", ken_burns=True, burn_subs=True, prefix="STUDIO03"):
    from moviepy.editor import ImageClip, VideoFileClip, AudioFileClip, CompositeAudioClip, concatenate_videoclips, concatenate_audioclips
    target_w, target_h = (1080, 1920) if "9:16" in aspect_out else (1920, 1080)
    audio_tracks, total_dur = [], 0.0
    if voice_path and os.path.exists(voice_path):
        vc = AudioFileClip(voice_path); audio_tracks.append(vc); total_dur = max(total_dur, vc.duration)
    if music_path and os.path.exists(music_path):
        mc = AudioFileClip(music_path).volumex(float(bgm_vol) * (0.70 if audio_tracks else 1.0))
        if total_dur > 0:
            if mc.duration < total_dur:
                mc = concatenate_audioclips([mc] * (int(total_dur // mc.duration) + 1))
            mc = mc.subclip(0, total_dur)
        else:
            total_dur = mc.duration
        audio_tracks.append(mc)
    if total_dur <= 0:
        total_dur = len(media_paths) * 4.5

    per_clip_dur = max(2.5, total_dur / len(media_paths))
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
                c = c.resize(lambda t, d=d, dur=per_clip_dur: 1.0 + 0.06 * (t / dur) if d == 1 else 1.06 - 0.06 * (t / dur))
        clips.append(c)

    video = concatenate_videoclips(clips, method="compose").subclip(0, total_dur)
    if audio_tracks:
        video = video.set_audio(CompositeAudioClip(audio_tracks))
    raw_out = os.path.join(HUB, SUBFOLDERS["exports"], f"_raw_{_ts()}.mp4")
    final_out = os.path.join(HUB, SUBFOLDERS["exports"], f"{prefix}_{_ts()}.mp4")
    video.write_videofile(raw_out, fps=24, codec="libx264", audio_codec="aac", verbose=False, logger=None)
    if burn_subs and voice_path and os.path.exists(voice_path):
        srt_path = os.path.join(HUB, SUBFOLDERS["exports"], f"_subs_{_ts()}.srt")
        _transcribe_srt(voice_path, srt_path, True)
        style_str = "FontName=DejaVu Sans,FontSize=22,Bold=1,PrimaryColour=&H0000FFFF,OutlineColour=&H00000000,BorderStyle=1,Outline=2,Shadow=1,Alignment=2,MarginV=85"
        subprocess.run(["ffmpeg", "-y", "-i", raw_out, "-vf", f"subtitles={srt_path}:force_style='{style_str}'", "-c:a", "copy", final_out], check=True, capture_output=True)
        os.remove(raw_out); os.remove(srt_path)
    else:
        shutil.move(raw_out, final_out)
    return save_and_sync(final_out, "exports")

# ================================================================== MODULE 1: DOCUMENTARY STUDIO
DOC_STYLES = {
    "Investigative / Dark Mystery Documentary (Netflix / Vox Feel)": "cinematic documentary film frame, moody dramatic natural lighting, deep shadows, archival realism, 35mm documentary lens, authentic environment",
    "Historical & Cultural Heritage Documentary": "epic historical documentary still, golden hour natural light, rich architectural and cultural realism, atmospheric dust, cinema camera",
    "Real-Life Human Story / Biography Documentary": "candid emotional documentary portrait, raw natural skin texture, shallow depth of field, authentic real-life setting",
    "Science, Space & Future Tech Documentary": "photorealistic high-detail documentary visualization, dramatic studio and natural lighting, crisp 8k realism",
}

def build_documentary_blueprint(topic, doc_style, lang_mode, chapters_count, custom_angles):
    try:
        t = (topic or "").strip()
        if not t:
            return "", "", "❌ Documentary ka topic likhein."
        n = max(3, min(10, int(chapters_count or 5)))
        narration_blocks = []
        visual_cues = []
        for i in range(1, n + 1):
            raw_n = (
                f"Chapter {i}: {t} ki kahani mein yeh mod sabse ahem hai. "
                f"Ground reality dekhein toh jo baahar se dikhta hai, uske peeche ek gehri sacchai chhupi hoti hai."
            )
            spoken = humanize_spoken_text(raw_n, add_pauses=True)
            narration_blocks.append(spoken)
            cue = f"{t}, chapter {i}, {custom_angles or 'authentic documentary scene'}, {DOC_STYLES.get(doc_style, '')}"
            visual_cues.append(cue)

        full_narration = "\n\n".join(narration_blocks)
        visual_script = "\n".join(visual_cues)
        s_path = os.path.join(HUB, SUBFOLDERS["scripts"], f"doc_{_ts()}.txt")
        with open(s_path, "w", encoding="utf-8") as f:
            f.write(f"DOCUMENTARY: {t}\nSTYLE: {doc_style}\n\nNARRATION:\n{full_narration}\n\nVISUAL CUES:\n" + "\n".join([f"[VISUAL SCENE: {c}]" for c in visual_cues]))
        save_and_sync(s_path, "scripts")
        return full_narration, visual_script, f"✅ Documentary Blueprint & Narration ready ({n} chapters)!"
    except Exception:
        return "", "", _err()

def produce_full_documentary(narration_text, visual_lines, doc_model, doc_aspect, doc_voice, doc_bgm_saved, doc_bgm_up, bgm_vol, burn_subs):
    try:
        scenes = [l.strip() for l in (visual_lines or "").splitlines() if l.strip()]
        if not scenes:
            return None, [], "❌ Pehle Documentary Visual Cues generate ya paste karein."
        voice_path = None
        if (narration_text or "").strip():
            voice_path, _ = _tts_to_file(narration_text, doc_voice, rate_str="-4%", pitch_str="-2Hz", add_pauses=True)
        music_path = (doc_bgm_up if isinstance(doc_bgm_up, str) else doc_bgm_up.name) if doc_bgm_up is not None else (os.path.join(HUB, SUBFOLDERS["music"], doc_bgm_saved) if doc_bgm_saved and doc_bgm_saved != "None" else None)

        gallery, media_paths = [], []
        steps = 4 if ("Lightning" in doc_model or "schnell" in doc_model) else 25
        for idx, sc in enumerate(scenes[:8]):
            p, _ = _run_image_engine(sc, doc_aspect, doc_model, steps=steps, is_cartoon=False)
            gallery.append(p)
            media_paths.append(("img", p))

        final_vid, note = _render_timeline_mp4(media_paths, voice_path=voice_path, music_path=music_path, bgm_vol=bgm_vol, aspect_out=doc_aspect, ken_burns=True, burn_subs=burn_subs, prefix="DOCUMENTARY")
        return final_vid, gallery, f"📽️ Full Documentary Video Exported! {note}"
    except Exception:
        return None, [], _err()

# ================================================================== MODULE 2: FACE VIDEO & AI INFLUENCER STUDIO
def save_reference_face(img_file, face_name):
    try:
        if img_file is None:
            return "❌ Clear front-face photo upload karein.", gr.update(), gr.update()
        src = img_file if isinstance(img_file, str) else img_file.name
        clean = re.sub(r"[^a-zA-Z0-9_-]+", "_", (face_name or "Influencer_Face").strip()) or "Influencer_Face"
        ext = os.path.splitext(src)[1] or ".png"
        dest = os.path.join(HUB, SUBFOLDERS["faces"], f"{clean}{ext}")
        shutil.copy(src, dest)
        _, note = save_and_sync(dest, "faces")
        faces = list_hub_files("faces")
        return f"✅ Face '{os.path.basename(dest)}' saved! {note}", gr.update(choices=faces, value=os.path.basename(dest)), gr.update(choices=faces, value=os.path.basename(dest))
    except Exception:
        return _err(), gr.update(), gr.update()

def generate_face_photo(scene_prompt, my_idea, face_upload, saved_face, face_strength, aspect, model_choice, steps):
    try:
        ref_face = (face_upload if isinstance(face_upload, str) else face_upload.name) if face_upload is not None else (os.path.join(HUB, SUBFOLDERS["faces"], saved_face) if saved_face and saved_face != "None" else None)
        full_p = humanize_visual_prompt(
            scene_prompt,
            my_idea,
            "candid real-life photograph, natural skin pores, authentic human expression, natural lighting, 85mm DSLR lens, unretouched",
            "High (Raw Human / Real-World Feel)",
        )
        if not full_p:
            return None, "❌ Face scene prompt likhein."
        path, note = _run_image_engine(full_p, aspect, model_choice, ref_face_path=ref_face, face_strength=face_strength, steps=steps, is_cartoon=False)
        return path, f"🧑 Face-Consistent Photo Ready! {note}"
    except Exception:
        return None, _err()

def animate_face_svd(face_img_in, motion_bucket, fps_val, smooth_60fps):
    try:
        from diffusers.utils import export_to_video
        if face_img_in is None:
            return None, "❌ Pehle ek face photo upload ya generate karein."
        src = face_img_in if isinstance(face_img_in, str) else face_img_in.name
        orig = Image.open(src).convert("RGB")
        im = orig.resize((576, 1024) if orig.height > orig.width else (1024, 576))
        pipe = _use("vid:svd", _load_svd_i2v)
        frames = pipe(im, decode_chunk_size=4, motion_bucket_id=int(motion_bucket), noise_aug_strength=0.02, num_frames=25).frames[0]
        raw_out = os.path.join(HUB, SUBFOLDERS["raw_videos"], f"_face_raw_{_ts()}.mp4")
        out = os.path.join(HUB, SUBFOLDERS["raw_videos"], f"face_motion_{_ts()}.mp4")
        export_to_video(frames, raw_out, fps=int(fps_val))
        if smooth_60fps:
            subprocess.run(["ffmpeg", "-y", "-i", raw_out, "-vf", "minterpolate=fps=60:mi_mode=blend", "-c:v", "libx264", "-pix_fmt", "yuv420p", out], check=True, capture_output=True)
            os.remove(raw_out)
        else:
            shutil.move(raw_out, out)
        path, note = save_and_sync(out, "raw_videos")
        return path, f"🎬 Natural Face Motion Video Ready! {note}"
    except Exception:
        return None, _err()

def generate_talking_face_video(face_img, saved_face, dialogue_text, tts_voice, voice_upload, saved_voice):
    try:
        ref_face = (face_img if isinstance(face_img, str) else face_img.name) if face_img is not None else (os.path.join(HUB, SUBFOLDERS["faces"], saved_face) if saved_face and saved_face != "None" else None)
        if not ref_face or not os.path.exists(ref_face):
            return None, "❌ Face photo upload ya select karein."

        ref_audio = None
        if voice_upload is not None:
            ref_audio = voice_upload if isinstance(voice_upload, str) else voice_upload.name
        elif (dialogue_text or "").strip():
            ref_audio, _ = _tts_to_file(dialogue_text, tts_voice, rate_str="-3%", pitch_str="-2Hz", add_pauses=True)
        elif saved_voice and saved_voice != "None":
            cand = os.path.join(HUB, SUBFOLDERS["voices"], saved_voice)
            if os.path.exists(cand):
                ref_audio = cand

        if not ref_audio or not os.path.exists(ref_audio):
            return None, "❌ Dialogue likhein ya Voiceover audio upload/select karein."

        _ensure_model_from_drive("numz/wav2lip_studio")
        w2l_dir = "/kaggle/working/Wav2Lip" if os.path.isdir("/kaggle/working") else os.path.abspath("Wav2Lip")
        ckpts = glob.glob(os.path.join(HUB, SUBFOLDERS["cache"], "**", "*wav2lip*.pth"), recursive=True)
        out = os.path.join(HUB, SUBFOLDERS["raw_videos"], f"talking_face_{_ts()}.mp4")
        if ckpts and not os.path.exists(w2l_dir):
            subprocess.run(["git", "clone", "-q", "https://github.com/Rudrabha/Wav2Lip.git", w2l_dir], check=False)
        if ckpts and os.path.exists(os.path.join(w2l_dir, "inference.py")):
            r = subprocess.run(["python", os.path.join(w2l_dir, "inference.py"), "--checkpoint_path", ckpts[0], "--face", ref_face, "--audio", ref_audio, "--outfile", out], capture_output=True, text=True)
            if r.returncode == 0 and os.path.exists(out):
                path, note = save_and_sync(out, "raw_videos")
                return path, f"🗣️ True Lip-Sync Face Video Ready! {note}"

        subprocess.run(["ffmpeg", "-y", "-loop", "1", "-i", ref_face, "-i", ref_audio, "-vf", "scale=720:1280:force_original_aspect_ratio=decrease,pad=720:1280:(ow-iw)/2:(oh-ih)/2,zoompan=z='min(zoom+0.0005,1.08)':d=1:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=720x1280", "-c:v", "libx264", "-tune", "stillimage", "-c:a", "aac", "-b:a", "192k", "-pix_fmt", "yuv420p", "-shortest", out], check=True, capture_output=True)
        path, note = save_and_sync(out, "raw_videos")
        return path, f"🗣️ Talking Face Video Ready! {note}"
    except Exception:
        return None, _err()

# ================================================================== MODULE 3: CARTOON & STORY ANIMATION STUDIO
CARTOON_STYLES = {
    "🧸 3D Pixar / Disney Animated Movie Style": "3D Pixar Disney animated movie still, expressive big eyes, soft subsurface lighting, vibrant colorful 3D character render, octane render, 8k",
    "📚 2D Kids Story Book / Panchatantra Cartoon": "colorful 2D children's storybook cartoon illustration, clean hand-drawn outlines, warm expressive characters, painted background",
    "🎌 Modern Anime / Emotional Slice-of-Life": "high-detail modern anime cinematic key visual, dramatic sunlight rays, crisp lineart, vibrant colors, expressive emotion",
    "🎨 Indian Folk / Mythological 2D Animation": "rich Indian traditional storybook animation style, vibrant warm colors, expressive characters, detailed temple and forest backdrop",
}

def generate_cartoon_scene(prompt, char_details, c_style, c_aspect, c_model, steps):
    try:
        full_p = humanize_visual_prompt(prompt, char_details, CARTOON_STYLES.get(c_style, ""), "Balanced (Lifelike & Clean)")
        if not full_p:
            return None, "❌ Cartoon scene prompt likhein."
        path, note = _run_image_engine(full_p, c_aspect, c_model, steps=steps, is_cartoon=True)
        return path, f"🧸 Cartoon Frame Ready! {note}"
    except Exception:
        return None, _err()

def generate_cartoon_video_clip(prompt, char_details, c_style, c_engine, c_aspect, steps):
    try:
        from diffusers.utils import export_to_video
        full_p = humanize_visual_prompt(prompt, char_details, CARTOON_STYLES.get(c_style, ""), "Balanced (Lifelike & Clean)")
        if not full_p:
            return None, "❌ Cartoon animation prompt likhein."
        if "CogVideoX" in c_engine:
            pipe = _use("vid:cogvideox", _load_cogvideox)
            frames = pipe(prompt=full_p, num_videos_per_prompt=1, num_inference_steps=max(20, int(steps)), num_frames=49, guidance_scale=6.0).frames[0]
            out = os.path.join(HUB, SUBFOLDERS["raw_videos"], f"cartoon_cog_{_ts()}.mp4"); export_to_video(frames, out, fps=8)
        else:
            w, h = (320, 576) if "9:16" in c_aspect else (576, 320)
            pipe = _use("vid:zeroscope", _load_zeroscope_t2v)
            frames = pipe(prompt=full_p, negative_prompt="blurry, distorted, jittery, watermark", height=h, width=w, num_frames=24, num_inference_steps=int(steps), guidance_scale=7.5).frames[0]
            out = os.path.join(HUB, SUBFOLDERS["raw_videos"], f"cartoon_zs_{_ts()}.mp4"); export_to_video(frames, out, fps=12)
        path, note = save_and_sync(out, "raw_videos")
        return path, f"🎬 Cartoon Animation Clip Ready! {note}"
    except Exception:
        return None, _err()

def produce_cartoon_story_episode(story_lines, narration_text, c_style, c_aspect, c_model, c_voice, burn_subs):
    try:
        lines = [l.strip() for l in (story_lines or "").splitlines() if l.strip()]
        if not lines:
            return None, [], "❌ Har line par 1 cartoon scene likhein."
        voice_path = None
        if (narration_text or "").strip():
            voice_path, _ = _tts_to_file(narration_text, c_voice, rate_str="-2%", pitch_str="+2Hz", add_pauses=True)
        gallery, media_paths = [], []
        steps = 4 if ("Lightning" in c_model or "schnell" in c_model) else 25
        for sc in lines[:8]:
            full_p = humanize_visual_prompt(sc, "", CARTOON_STYLES.get(c_style, ""), "Balanced (Lifelike & Clean)")
            p, _ = _run_image_engine(full_p, c_aspect, c_model, steps=steps, is_cartoon=True)
            gallery.append(p)
            media_paths.append(("img", p))
        final_vid, note = _render_timeline_mp4(media_paths, voice_path=voice_path, aspect_out=c_aspect, ken_burns=True, burn_subs=burn_subs, prefix="CARTOON_EPISODE")
        return final_vid, gallery, f"🧸 Complete Cartoon Story Episode Ready! {note}"
    except Exception:
        return None, [], _err()

# ================================================================== MODULE 4: VISUAL, PROMPT & VOICE CLONER
def clone_visual_prompt(ref_img, custom_twist):
    try:
        if ref_img is None:
            return "❌ Reference photo, cartoon frame, ya viral thumbnail upload karein."
        from qwen_vl_utils import process_vision_info
        src = ref_img if isinstance(ref_img, str) else ref_img.name
        processor, model = _use("vision:qwen_vl", _load_qwen_vl)
        instruction = (
            "Analyze this image in ultra-detailed visual terms (subject, pose, facial expression, clothing, lighting, camera angle, color palette, background, and art/photo style) "
            f"and write a natural, realistic AI generation prompt. User twist: {custom_twist or 'keep exact visual style and mood'}. Output ONLY the ready prompt."
        )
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

def clone_and_regenerate_image(ref_img, custom_twist, aspect, model_choice):
    try:
        cloned_p = clone_visual_prompt(ref_img, custom_twist)
        if cloned_p.startswith("❌"):
            return cloned_p, None, cloned_p
        steps = 4 if ("Lightning" in model_choice or "schnell" in model_choice) else 25
        out_path, note = _run_image_engine(cloned_p, aspect, model_choice, steps=steps, is_cartoon=False)
        return cloned_p, out_path, f"👁️ Cloned & Re-Generated! {note}"
    except Exception:
        return "", None, _err()

def save_reference_voice(audio_file, voice_label):
    try:
        if audio_file is None:
            return "❌ Reference voice sample upload karein.", gr.update()
        src = audio_file if isinstance(audio_file, str) else audio_file.name
        clean = re.sub(r"[^a-zA-Z0-9_-]+", "_", (voice_label or "Cloned_Voice_Ref").strip()) or "Cloned_Voice_Ref"
        ext = os.path.splitext(src)[1] or ".wav"
        dest = os.path.join(HUB, SUBFOLDERS["ref_voices"], f"{clean}{ext}")
        shutil.copy(src, dest)
        _, note = save_and_sync(dest, "ref_voices")
        rv = list_hub_files("ref_voices")
        return f"✅ Reference Voice saved in Hub: {os.path.basename(dest)} ({note})", gr.update(choices=rv, value=os.path.basename(dest))
    except Exception:
        return _err(), gr.update()

def remove_or_replace_bg(img_in, mode, bg_color_hex, new_bg_img):
    try:
        if img_in is None:
            return None, "❌ Image upload karein."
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
            return None, "❌ Image upload karein."
        src = img_in if isinstance(img_in, str) else img_in.name
        im = Image.open(src).convert("RGB")
        im = im.resize((int(im.width * scale_factor), int(im.height * scale_factor)), Image.Resampling.LANCZOS)
        im = im.filter(ImageFilter.UnsharpMask(radius=1.5, percent=int(sharpness * 100), threshold=2))
        im = ImageEnhance.Contrast(im).enhance(float(contrast))
        out = os.path.join(HUB, SUBFOLDERS["images"], f"upscaled_{_ts()}.png"); im.save(out, quality=98)
        path, note = save_and_sync(out, "images")
        return path, f"🔍 4K Enhanced ({im.width}x{im.height})! {note}"
    except Exception:
        return None, _err()

# ================================================================== MODULE 5: AI VIDEO & AUDIO DUBBER
DUB_VOICES = {
    "Hindi Male — Natural Deep (hi-IN-MadhurNeural)": ("hi", "hi-IN-MadhurNeural"),
    "Hindi Female — Warm & Clear (hi-IN-SwaraNeural)": ("hi", "hi-IN-SwaraNeural"),
    "Indian English Female (en-IN-NeerjaNeural)": ("en", "en-IN-NeerjaNeural"),
    "Indian English Male (en-IN-PrabhatNeural)": ("en", "en-IN-PrabhatNeural"),
    "Bengali Female (bn-IN-TanishaaNeural)": ("bn", "bn-IN-TanishaaNeural"),
    "Tamil Female (ta-IN-PallaviNeural)": ("ta", "ta-IN-PallaviNeural"),
    "Telugu Female (te-IN-ShrutiNeural)": ("te", "te-IN-ShrutiNeural"),
    "Marathi Female (mr-IN-AarohiNeural)": ("mr", "mr-IN-AarohiNeural"),
    "Gujarati Female (gu-IN-DhwaniNeural)": ("gu", "gu-IN-DhwaniNeural"),
}

def extract_and_translate_for_dub(media_in, target_lang_label, humanize_dub):
    try:
        if media_in is None:
            return "", "", "❌ Pehle koi video ya audio file upload karein."
        src = media_in if isinstance(media_in, str) else media_in.name
        wav_tmp = os.path.join(HUB, SUBFOLDERS["exports"], f"_dub_src_{_ts()}.wav")
        subprocess.run(["ffmpeg", "-y", "-i", src, "-vn", "-ac", "1", "-ar", "16000", wav_tmp], check=True, capture_output=True)

        from faster_whisper import WhisperModel
        device = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
        model = WhisperModel("small", device=device, compute_type="float16" if device == "cuda" else "int8")
        segments, _ = model.transcribe(wav_tmp)
        orig_txt = " ".join([s.text.strip() for s in segments if s.text.strip()]).strip()
        os.remove(wav_tmp)

        if not orig_txt:
            return "", "", "❌ Audio mein clear speech detect nahi hui."

        lang_code, _ = DUB_VOICES[target_lang_label]
        try:
            from deep_translator import GoogleTranslator
            translated = GoogleTranslator(source="auto", target=lang_code).translate(orig_txt)
        except Exception:
            translated = orig_txt

        if humanize_dub:
            translated = humanize_spoken_text(translated, add_pauses=True)
        return orig_txt, translated, "✅ Transcript & Humanized Dubbing Script ready! Zaroorat ho toh neeche edit karke Dubbed Video render karein."
    except Exception:
        return "", "", _err()

def save_bgm_track(audio_file, bgm_label):
    try:
        if audio_file is None:
            return "❌ Pehle koi BGM file upload karein.", gr.update()
        src = audio_file if isinstance(audio_file, str) else audio_file.name
        clean = re.sub(r"[^a-zA-Z0-9_-]+", "_", (bgm_label or "Doc_BGM").strip()) or "Doc_BGM"
        ext = os.path.splitext(src)[1] or ".mp3"
        dest = os.path.join(HUB, SUBFOLDERS["music"], f"{clean}{ext}")
        shutil.copy(src, dest)
        _, note = save_and_sync(dest, "music")
        tracks = list_hub_files("music")
        return f"✅ BGM Saved: {os.path.basename(dest)} ({note})", gr.update(choices=tracks, value=os.path.basename(dest))
    except Exception:
        return _err(), gr.update()

def render_dubbed_video(media_in, edited_dub_script, target_lang_label, rate_str, pitch_str, keep_bg_audio, bg_audio_vol, sync_lips_wav2lip, burn_subs):
    try:
        if media_in is None:
            return None, None, "❌ Pehle source video ya audio upload karein."
        if not (edited_dub_script or "").strip():
            return None, None, "❌ Pehle Step 1 se transcript nikaalein ya dubbing script likhein."

        src = media_in if isinstance(media_in, str) else media_in.name
        _, voice_id = DUB_VOICES[target_lang_label]
        dub_audio_path, note_aud = _tts_to_file(edited_dub_script, voice_id, rate_str=rate_str or "-2%", pitch_str=pitch_str or "-1Hz", add_pauses=False)

        is_video = src.lower().endswith((".mp4", ".mov", ".mkv", ".webm", ".avi"))
        if not is_video:
            return None, dub_audio_path, f"🎙️ Dubbed Audio Ready! {note_aud}"

        video_source = src
        if sync_lips_wav2lip:
            _ensure_model_from_drive("numz/wav2lip_studio")
            w2l_dir = "/kaggle/working/Wav2Lip" if os.path.isdir("/kaggle/working") else os.path.abspath("Wav2Lip")
            ckpts = glob.glob(os.path.join(HUB, SUBFOLDERS["cache"], "**", "*wav2lip*.pth"), recursive=True)
            lip_vid = os.path.join(HUB, SUBFOLDERS["exports"], f"_dub_lip_{_ts()}.mp4")
            if ckpts and not os.path.exists(w2l_dir):
                subprocess.run(["git", "clone", "-q", "https://github.com/Rudrabha/Wav2Lip.git", w2l_dir], check=False)
            if ckpts and os.path.exists(os.path.join(w2l_dir, "inference.py")):
                r = subprocess.run(["python", os.path.join(w2l_dir, "inference.py"), "--checkpoint_path", ckpts[0], "--face", src, "--audio", dub_audio_path, "--outfile", lip_vid], capture_output=True, text=True)
                if r.returncode == 0 and os.path.exists(lip_vid):
                    video_source = lip_vid

        raw_dub_vid = os.path.join(HUB, SUBFOLDERS["exports"], f"_dub_raw_{_ts()}.mp4")
        final_dub_vid = os.path.join(HUB, SUBFOLDERS["exports"], f"DUBBED_{_ts()}.mp4")

        if keep_bg_audio:
            cmd = [
                "ffmpeg", "-y", "-i", src, "-i", video_source, "-i", dub_audio_path,
                "-filter_complex", f"[0:a]volume={float(bg_audio_vol)}[bg];[2:a]volume=1.0[fg];[bg][fg]amix=inputs=2:duration=longest:dropout_transition=2[aout]",
                "-map", "1:v:0", "-map", "[aout]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", raw_dub_vid
            ]
            r = subprocess.run(cmd, capture_output=True)
            if r.returncode != 0:
                subprocess.run(["ffmpeg", "-y", "-i", video_source, "-i", dub_audio_path, "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", raw_dub_vid], check=True, capture_output=True)
        else:
            subprocess.run(["ffmpeg", "-y", "-i", video_source, "-i", dub_audio_path, "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", raw_dub_vid], check=True, capture_output=True)

        if burn_subs:
            srt_path = os.path.join(HUB, SUBFOLDERS["exports"], f"_dub_subs_{_ts()}.srt")
            _transcribe_srt(dub_audio_path, srt_path, True)
            style_str = "FontName=DejaVu Sans,FontSize=22,Bold=1,PrimaryColour=&H0000FFFF,OutlineColour=&H00000000,BorderStyle=1,Outline=2,Shadow=1,Alignment=2,MarginV=85"
            subprocess.run(["ffmpeg", "-y", "-i", raw_dub_vid, "-vf", f"subtitles={srt_path}:force_style='{style_str}'", "-c:a", "copy", final_dub_vid], check=True, capture_output=True)
            os.remove(raw_dub_vid); os.remove(srt_path)
        else:
            shutil.move(raw_dub_vid, final_dub_vid)

        path, note = save_and_sync(final_dub_vid, "exports")
        return path, dub_audio_path, f"🌐 Dubbed Video Ready! {note}"
    except Exception:
        return None, None, _err()

# ------------------------------------------------------------------ UI & Resilient Auto-Tunnel Launcher (Matches Studio 01 & 02 Dark Gold Theme)
CSS = """
:root, .dark, body, html, gradio-app, .gradio-container, .main, .wrap, .contain {
  --body-background-fill:#090b10 !important;
  --background-fill-primary:#111622 !important;
  --background-fill-secondary:#111622 !important;
  --block-background-fill:#111622 !important;
  --block-border-color:#243049 !important;
  --input-background-fill:#182030 !important;
  --input-border-color:#2d3b59 !important;
  --body-text-color:#f8fafc !important;
  --body-text-color-subdued:#cbd5e1 !important;
  --block-label-text-color:#fbbf24 !important;
  --block-title-text-color:#fbbf24 !important;
  --border-color-primary:#243049 !important;
  --color-accent:#f59e0b !important;
  --button-primary-background-fill:#f59e0b !important;
  --button-primary-background-fill-hover:#d97706 !important;
  --button-primary-text-color:#000000 !important;
  --button-secondary-background-fill:#182030 !important;
  --button-secondary-background-fill-hover:#222d44 !important;
  --button-secondary-text-color:#f8fafc !important;
  background-color:#090b10 !important;
  color:#f8fafc !important;
}
.gradio-container .block, .gradio-container .form, .gradio-container .panel, .gradio-container .tabitem {
  background:#111622 !important;
  border-color:#243049 !important;
  color:#f8fafc !important;
}
.gradio-container input, .gradio-container textarea, .gradio-container select {
  background:#182030 !important;
  color:#f8fafc !important;
  border-color:#2d3b59 !important;
}
.gradio-container label span, .gradio-container .label-wrap span {
  color:#fbbf24 !important;
  font-weight:600 !important;
}
.gradio-container button.primary {
  background:#f59e0b !important;
  color:#000000 !important;
  font-weight:700 !important;
}
.gradio-container button.secondary {
  background:#182030 !important;
  color:#f8fafc !important;
  border:1px solid #2d3b59 !important;
}
.gradio-container .tab-nav button {
  background:#111622 !important;
  color:#cbd5e1 !important;
  border-color:#243049 !important;
  font-weight:600 !important;
}
.gradio-container .tab-nav button.selected {
  background:#182030 !important;
  color:#fbbf24 !important;
  border-bottom:2px solid #f59e0b !important;
}
.gradio-container input[type="checkbox"], .gradio-container input[type="radio"] {
  appearance: auto !important; -webkit-appearance: checkbox !important;
  accent-color:#f59e0b !important; width:18px !important; height:18px !important;
}
#hdr h1 { color:#fbbf24 !important; margin:0; }
#hdr p, #hdr .prose { color:#cbd5e1 !important; }
"""

def _studio_theme():
    return gr.themes.Base(
        primary_hue="amber",
        neutral_hue="slate",
    ).set(
        body_background_fill="#090b10",
        body_background_fill_dark="#090b10",
        background_fill_primary="#111622",
        background_fill_primary_dark="#111622",
        background_fill_secondary="#111622",
        background_fill_secondary_dark="#111622",
        block_background_fill="#111622",
        block_background_fill_dark="#111622",
        input_background_fill="#182030",
        input_background_fill_dark="#182030",
        body_text_color="#f8fafc",
        body_text_color_dark="#f8fafc",
        block_label_text_color="#fbbf24",
        block_label_text_color_dark="#fbbf24",
        block_title_text_color="#fbbf24",
        block_title_text_color_dark="#fbbf24",
        border_color_primary="#243049",
        border_color_primary_dark="#243049",
        button_primary_background_fill="#f59e0b",
        button_primary_background_fill_dark="#f59e0b",
        button_primary_text_color="#000000",
        button_primary_text_color_dark="#000000",
        button_secondary_background_fill="#182030",
        button_secondary_background_fill_dark="#182030",
        button_secondary_text_color="#f8fafc",
        button_secondary_text_color_dark="#f8fafc",
    )

def build_ui():
    theme = _studio_theme()
    import inspect
    kw = {"title": "Studio 03 — Documentary, Face Video, Cartoon, Cloner & Dubber"}
    blocks_params = inspect.signature(gr.Blocks.__init__).parameters
    if "theme" in blocks_params:
        kw["theme"] = theme
    if "css" in blocks_params:
        kw["css"] = CSS
    with gr.Blocks(**kw) as demo:
        # Force dark gold CSS & dark mode class in Gradio 5 & Gradio 6+
        gr.HTML(f"<style>{CSS}</style><script>document.documentElement.classList.add('dark');document.body.classList.add('dark');</script>")
        with gr.Row(elem_id="hdr"):
            gr.Markdown("# 🎬 Studio 03 — Documentary, Face Video, Cartoon, Cloner & Dubber\nHumanize & Real Master Edition • Connected to your 10 Cached Google Drive Models • 19.5GB Disk-Safe.")
            with gr.Column(scale=0, min_width=320):
                vram_btn = gr.Button("🧹 Clear VRAM & Temp Cache", variant="secondary")
                gpu_box = gr.Textbox(value=gpu_status(), show_label=False, interactive=False)
        banner = gr.Textbox(value=drive_status(), show_label=False, interactive=False)
        vram_btn.click(clear_vram_and_disk, None, gpu_box)

        with gr.Accordion("☁️ Google Drive Sync & Model Verification (Connect Your 10 Cached Models)", open=False):
            with gr.Row():
                secrets = gr.File(label="client_secrets.json (auto-detected if attached)", file_types=[".json"], height=90)
                with gr.Column():
                    s1 = gr.Button("Step 1: Generate Google Sign-In Link", variant="primary")
                    link = gr.Markdown()
            with gr.Row():
                code = gr.Textbox(label="Step 2: Paste Verification Code", scale=2)
                s2 = gr.Button("Connect & Sync Drive Hub", variant="primary", scale=1)
            dmsg = gr.Textbox(label="Drive status", interactive=False)
            s1.click(drive_step1, secrets, link)

            with gr.Row():
                hf_tok_box = gr.Textbox(label="Optional HF Token (only if FLUX needs token fallback)", type="password")
                hf_tok_btn = gr.Button("🔐 Apply HF Token", variant="secondary")
                chk_drv_btn = gr.Button("✅ Verify 10 Cached Models on Drive", variant="secondary")
                ref_hub_btn = gr.Button("♻️ Refresh Hub Assets", variant="secondary")
            hub_check_msg = gr.Textbox(label="Drive Models & Hub Status", interactive=False, lines=4)
            hf_tok_btn.click(set_hf_token, hf_tok_box, hub_check_msg)
            chk_drv_btn.click(verify_drive_models, None, hub_check_msg)

        with gr.Tabs():
            # ---------------- 1. DOCUMENTARY STUDIO ----------------
            with gr.Tab("📽️ 1. Documentary Studio"):
                gr.Markdown("### Long-Form & Short-Form Documentary Builder (Humanized Narration + Cinematic Visuals + Ken Burns + BGM + Subtitles)")
                with gr.Row():
                    doc_topic = gr.Textbox(label="Documentary Topic", placeholder="e.g. Bharat ke rahasyamayi mandiron ki asli kahani, ya ISRO ka safar...")
                    doc_style = gr.Dropdown(list(DOC_STYLES), value=list(DOC_STYLES)[0], label="Documentary Style")
                    doc_lang = gr.Dropdown(["Hinglish / Hindi", "English"], value="Hinglish / Hindi", label="Narration Language")
                    doc_chapters = gr.Slider(3, 10, value=5, step=1, label="Chapters / Scenes")
                doc_angles = gr.Textbox(label="💡 Apna Khud Ka Angle / Research Facts / Visual Mood", placeholder="e.g. Real archival feel, dramatic shadows, emotional human perspective...")
                doc_bp_btn = gr.Button("📜 Step 1: Generate Documentary Script & Visual Cues", variant="primary")
                with gr.Row():
                    doc_narr_box = gr.Textbox(label="Humanized Documentary Narration (Editable)", lines=7)
                    doc_vis_box = gr.Textbox(label="Visual Cues (1 Scene per line — Editable)", lines=7)
                with gr.Row():
                    doc_model = gr.Dropdown(IMAGE_MODELS, value=IMAGE_MODELS[0], label="Visual Engine")
                    doc_aspect = gr.Dropdown(list(ASPECT_RATIOS), value="16:9 Horizontal (YouTube / Documentary — 1344x768)", label="Format")
                    doc_voice = gr.Dropdown(["hi-IN-MadhurNeural", "hi-IN-SwaraNeural", "en-IN-PrabhatNeural", "en-IN-NeerjaNeural"], value="hi-IN-MadhurNeural", label="Narrator Voice")
                with gr.Row():
                    doc_bgm_saved = gr.Dropdown(choices=list_hub_files("music"), value="None", label="Saved Documentary BGM")
                    doc_bgm_up = gr.Audio(label="Or Upload BGM", type="filepath")
                    doc_bgm_name = gr.Textbox(label="Save BGM As", value="Doc_BGM")
                    doc_bgm_save_btn = gr.Button("💾 Save BGM to Hub", variant="secondary")
                with gr.Row():
                    doc_bgm_vol = gr.Slider(0.05, 0.50, value=0.20, step=0.05, label="BGM Volume")
                    doc_subs = gr.Checkbox(value=True, label="Burn Synced Captions")
                doc_render_btn = gr.Button("🎬 Step 2: Render Complete Documentary Video (MP4)", variant="primary")
                with gr.Row():
                    doc_vid_out = gr.Video(label="Final Documentary Video")
                    doc_gal_out = gr.Gallery(label="Generated Documentary Frames", columns=3)
                doc_msg = gr.Textbox(label="Documentary Status", interactive=False)

            # ---------------- 2. FACE VIDEO STUDIO ----------------
            with gr.Tab("🧑 2. Face Video & AI Influencer"):
                with gr.Accordion("🧬 Reference Face Vault (Save Once, Use Everywhere)", open=True):
                    with gr.Row():
                        face_up = gr.Image(label="Upload Clear Front Face Photo", type="filepath")
                        with gr.Column():
                            face_lbl = gr.Textbox(label="Character / Influencer Name", value="Main_Face")
                            face_save_btn = gr.Button("💾 Save Face to Drive Hub", variant="secondary")
                            face_saved_dd = gr.Dropdown(choices=list_hub_files("faces"), value="None", label="Saved Reference Faces")
                            face_lock_str = gr.Slider(0.20, 1.00, value=0.68, step=0.04, label="Face Identity Lock Strength")
                    face_vault_msg = gr.Textbox(label="Face Vault Status", interactive=False)

                with gr.Tab("A — Face-Consistent Real Photo Generator"):
                    with gr.Row():
                        fp_prompt = gr.Textbox(label="Scene Prompt", lines=2, placeholder="e.g. Young Indian creator sitting in a cozy Indore cafe talking to camera, candid natural light...")
                        fp_idea = gr.Textbox(label="💡 Outfit / Expression / Camera Angle", lines=2)
                    with gr.Row():
                        fp_aspect = gr.Dropdown(list(ASPECT_RATIOS), value="9:16 Vertical (Reels / Shorts — 768x1344)", label="Aspect Ratio")
                        fp_model = gr.Dropdown(IMAGE_MODELS, value=IMAGE_MODELS[0], label="Engine")
                        fp_steps = gr.Slider(4, 35, value=25, step=1, label="Steps")
                    fp_btn = gr.Button("📸 Generate Real Face-Locked Photo", variant="primary")
                    fp_out = gr.Image(label="Generated Face Photo", type="filepath")
                    fp_send_btn = gr.Button("➡️ Send Generated Photo to Motion (Tab B) & Lip-Sync (Tab C)", variant="secondary")
                    fp_msg = gr.Textbox(label="Status", interactive=False)

                with gr.Tab("B — Face-to-Video Motion Animator (SVD-XT 60fps)"):
                    fv_in = gr.Image(label="Upload or Send Face Photo", type="filepath")
                    with gr.Row():
                        fv_motion = gr.Slider(40, 200, value=115, step=5, label="Natural Head/Camera Motion")
                        fv_fps = gr.Slider(6, 24, value=10, step=1, label="Base FPS")
                        fv_60fps = gr.Checkbox(value=True, label="✨ Smooth 60fps Interpolation")
                    fv_btn = gr.Button("🎞️ Animate Face Photo into Video", variant="primary")
                    fv_out = gr.Video(label="Animated Face Video")
                    fv_msg = gr.Textbox(label="Status", interactive=False)

                with gr.Tab("C — Talking Face Lip-Sync Video (Wav2Lip + Humanized Voice)"):
                    with gr.Row():
                        tf_face_up = gr.Image(label="Upload Face Photo", type="filepath")
                        tf_face_saved = gr.Dropdown(choices=list_hub_files("faces"), value="None", label="Or Pick Saved Face")
                    tf_dialogue = gr.Textbox(label="🗣️ Dialogue (Auto-Humanized with Natural Breath Pauses)", lines=3, placeholder="e.g. Dekho doston, aaj main aapko ek aisi real trick batane wala hoon jo aapka kaam aasan kar degi...")
                    with gr.Row():
                        tf_tts_voice = gr.Dropdown(["hi-IN-MadhurNeural", "hi-IN-SwaraNeural", "en-IN-NeerjaNeural", "en-IN-PrabhatNeural"], value="hi-IN-MadhurNeural", label="Voice")
                        tf_voice_up = gr.Audio(label="Or Upload Voiceover", type="filepath")
                        tf_voice_saved = gr.Dropdown(choices=list_hub_files("voices"), value="None", label="Or Pick Saved Voice")
                    tf_btn = gr.Button("🗣️ Generate Talking Face Video", variant="primary")
                    tf_out = gr.Video(label="Talking Face Video")
                    tf_msg = gr.Textbox(label="Status", interactive=False)

            # ---------------- 3. CARTOON STUDIO ----------------
            with gr.Tab("🧸 3. Cartoon & Story Animation"):
                with gr.Row():
                    ct_style = gr.Dropdown(list(CARTOON_STYLES), value=list(CARTOON_STYLES)[0], label="Cartoon Art Style")
                    ct_aspect = gr.Dropdown(list(ASPECT_RATIOS), value="9:16 Vertical (Reels / Shorts — 768x1344)", label="Aspect Ratio")
                    ct_model = gr.Dropdown(IMAGE_MODELS, value=IMAGE_MODELS[0], label="Cartoon Image Engine")
                    ct_steps = gr.Slider(4, 35, value=25, step=1, label="Steps")
                ct_prompt = gr.Textbox(label="Cartoon Scene Prompt", lines=2, placeholder="e.g. Cute 3D Pixar little boy and talking dog discovering a glowing tree in an Indian village...")
                ct_char = gr.Textbox(label="💡 Character Look / Emotion / Background Details", lines=2)
                with gr.Row():
                    ct_img_btn = gr.Button("🎨 Generate Cartoon Frame", variant="primary")
                    ct_vid_engine = gr.Dropdown(VIDEO_ENGINES, value=VIDEO_ENGINES[0], label="Cartoon Video Engine")
                    ct_vid_btn = gr.Button("🎬 Generate Direct Cartoon Video Clip", variant="primary")
                with gr.Row():
                    ct_img_out = gr.Image(label="Generated Cartoon Frame", type="filepath")
                    ct_vid_out = gr.Video(label="Generated Cartoon Clip")
                ct_msg = gr.Textbox(label="Cartoon Studio Status", interactive=False)

                gr.Markdown("### 📚 Multi-Scene Cartoon Story Episode Builder (Auto Voice + Captions + MP4)")
                with gr.Row():
                    ct_story_scenes = gr.Textbox(label="Cartoon Scenes (1 per line — up to 8 scenes)", lines=5)
                    ct_story_narr = gr.Textbox(label="Story Narration (Humanized Voiceover)", lines=5)
                with gr.Row():
                    ct_story_voice = gr.Dropdown(["hi-IN-SwaraNeural", "hi-IN-MadhurNeural", "en-IN-NeerjaNeural"], value="hi-IN-SwaraNeural", label="Storyteller Voice")
                    ct_story_subs = gr.Checkbox(value=True, label="Burn Story Subtitles")
                    ct_ep_btn = gr.Button("🚀 Render Full Cartoon Story Episode (MP4)", variant="primary")
                with gr.Row():
                    ct_ep_vid = gr.Video(label="Cartoon Story Episode")
                    ct_ep_gal = gr.Gallery(label="Story Frames", columns=3)
                ct_ep_msg = gr.Textbox(label="Episode Status", interactive=False)

            # ---------------- 4. CLONER STUDIO ----------------
            with gr.Tab("👁️ 4. Visual, Prompt & Voice Cloner"):
                with gr.Row():
                    cl_img = gr.Image(label="Upload Reference Photo / Cartoon / Viral Thumbnail", type="filepath")
                    with gr.Column():
                        cl_twist = gr.Textbox(label="💡 Apna Khud Ka Twist (Optional)", placeholder="e.g. Make it a candid Indian street scene, or convert to 3D Pixar style...")
                        cl_aspect = gr.Dropdown(list(ASPECT_RATIOS), value="9:16 Vertical (Reels / Shorts — 768x1344)", label="Output Ratio")
                        cl_model = gr.Dropdown(IMAGE_MODELS, value=IMAGE_MODELS[0], label="Re-Generation Engine")
                        with gr.Row():
                            cl_prompt_btn = gr.Button("👁️ Extract Detailed Prompt Only", variant="secondary")
                            cl_regen_btn = gr.Button("🧬 Clone Style & Generate New Image", variant="primary")
                with gr.Row():
                    cl_prompt_out = gr.Textbox(label="Cloned Prompt", lines=5)
                    cl_img_out = gr.Image(label="Cloned & Re-Generated Image", type="filepath")
                cl_msg = gr.Textbox(label="Cloner Status", interactive=False)

                gr.Markdown("### 🎙️ Reference Voice Vault & Quick Photo Cleanup (BG Remover + 4K Upscaler)")
                with gr.Row():
                    with gr.Column():
                        rv_up = gr.Audio(label="Upload Reference Voice Sample to Clone/Match", type="filepath")
                        rv_lbl = gr.Textbox(label="Voice Sample Name", value="My_Voice_Ref")
                        rv_save_btn = gr.Button("💾 Save Reference Voice to Hub", variant="secondary")
                        rv_saved_dd = gr.Dropdown(choices=list_hub_files("ref_voices"), value="None", label="Saved Voice References")
                        rv_msg = gr.Textbox(label="Voice Vault Status", interactive=False)
                    with gr.Column():
                        bg_mode = gr.Dropdown(["Transparent PNG (No Background)", "Solid Color Background", "Custom Image Background"], value="Transparent PNG (No Background)", label="BG Remover Mode")
                        bg_hex = gr.Textbox(label="Solid Color Hex", value="#0f172a")
                        bg_custom = gr.Image(label="Optional New BG", type="filepath")
                        with gr.Row():
                            bg_btn = gr.Button("✂️ Remove / Replace BG", variant="primary")
                            up_btn = gr.Button("🔍 4K Upscale & Sharpen", variant="primary")
                        clean_out = gr.Image(label="Cleaned / 4K Output", type="filepath")
                        clean_msg = gr.Textbox(label="Cleanup Status", interactive=False)

            # ---------------- 5. AI DUBBER STUDIO ----------------
            with gr.Tab("🌐 5. AI Video & Audio Dubber"):
                gr.Markdown("### Any Language Video / Audio Dubber (Whisper Transcribe -> Humanize & Translate -> Natural Voiceover -> Auto-Mixed Dubbed MP4)")
                with gr.Row():
                    dub_in = gr.File(label="Upload Source Video (.mp4/.mov) or Audio (.mp3/.wav)")
                    with gr.Column():
                        dub_target_lang = gr.Dropdown(list(DUB_VOICES), value="Hindi Male — Natural Deep (hi-IN-MadhurNeural)", label="Target Dubbing Language & Voice")
                        dub_hum = gr.Checkbox(value=True, label="✨ Humanize Dubbing Script (Natural Flow & Breath Pauses)")
                        dub_step1_btn = gr.Button("📝 Step 1: Extract & Translate Speech", variant="primary")
                with gr.Row():
                    dub_orig_box = gr.Textbox(label="Detected Original Transcript", lines=5)
                    dub_trans_box = gr.Textbox(label="Translated & Humanized Dubbing Script (Editable)", lines=5)
                with gr.Row():
                    dub_rate = gr.Textbox(label="Speech Speed", value="-2%")
                    dub_pitch = gr.Textbox(label="Voice Pitch", value="-1Hz")
                    dub_keep_bg = gr.Checkbox(value=True, label="Keep Faint Original BGM / Ambience")
                    dub_bg_vol = gr.Slider(0.05, 0.40, value=0.15, step=0.05, label="Original BGM Volume")
                    dub_lipsync = gr.Checkbox(value=False, label="🗣️ Sync Lips (Wav2Lip)")
                    dub_subs = gr.Checkbox(value=True, label="Burn Synced Subtitles")
                dub_step2_btn = gr.Button("🎬 Step 2: Render Final Dubbed Video & Audio", variant="primary")
                with gr.Row():
                    dub_vid_out = gr.Video(label="Final Dubbed Video (MP4)")
                    dub_aud_out = gr.Audio(label="Dubbed Voice Track (MP3)", type="filepath")
                dub_msg = gr.Textbox(label="Dubber Status", interactive=False)

        # Wire all callbacks cleanly with registered Gradio States
        st_scripts = gr.State()
        st_voices_extra = gr.State()
        st_imgs_extra = gr.State()
        st_vids_extra = gr.State()

        s2.click(drive_step2, code, [dmsg, banner, face_saved_dd, tf_face_saved, rv_saved_dd, st_scripts, tf_voice_saved, st_voices_extra, doc_bgm_saved])
        ref_hub_btn.click(refresh_all_hub_assets, None, [hub_check_msg, face_saved_dd, tf_face_saved, rv_saved_dd, st_scripts, tf_voice_saved, st_voices_extra, doc_bgm_saved, st_imgs_extra, st_vids_extra])

        # Module 1: Documentary
        doc_bgm_save_btn.click(save_bgm_track, [doc_bgm_up, doc_bgm_name], [doc_msg, doc_bgm_saved])
        doc_bp_btn.click(build_documentary_blueprint, [doc_topic, doc_style, doc_lang, doc_chapters, doc_angles], [doc_narr_box, doc_vis_box, doc_msg])
        doc_render_btn.click(produce_full_documentary, [doc_narr_box, doc_vis_box, doc_model, doc_aspect, doc_voice, doc_bgm_saved, doc_bgm_up, doc_bgm_vol, doc_subs], [doc_vid_out, doc_gal_out, doc_msg])

        # Module 2: Face Video
        face_save_btn.click(save_reference_face, [face_up, face_lbl], [face_vault_msg, face_saved_dd, tf_face_saved])
        fp_btn.click(generate_face_photo, [fp_prompt, fp_idea, face_up, face_saved_dd, face_lock_str, fp_aspect, fp_model, fp_steps], [fp_out, fp_msg])
        fp_send_btn.click(lambda p: (p, p, "✅ Photo sent to Motion Animator (Tab B) & Lip-Sync (Tab C)!"), fp_out, [fv_in, tf_face_up, fp_msg])
        fv_btn.click(animate_face_svd, [fv_in, fv_motion, fv_fps, fv_60fps], [fv_out, fv_msg])
        tf_btn.click(generate_talking_face_video, [tf_face_up, tf_face_saved, tf_dialogue, tf_tts_voice, tf_voice_up, tf_voice_saved], [tf_out, tf_msg])

        # Module 3: Cartoon
        ct_img_btn.click(generate_cartoon_scene, [ct_prompt, ct_char, ct_style, ct_aspect, ct_model, ct_steps], [ct_img_out, ct_msg])
        ct_vid_btn.click(generate_cartoon_video_clip, [ct_prompt, ct_char, ct_style, ct_vid_engine, ct_aspect, ct_steps], [ct_vid_out, ct_msg])
        ct_ep_btn.click(produce_cartoon_story_episode, [ct_story_scenes, ct_story_narr, ct_style, ct_aspect, ct_model, ct_story_voice, ct_story_subs], [ct_ep_vid, ct_ep_gal, ct_ep_msg])

        # Module 4: Cloner
        cl_prompt_btn.click(clone_visual_prompt, [cl_img, cl_twist], cl_prompt_out)
        cl_regen_btn.click(clone_and_regenerate_image, [cl_img, cl_twist, cl_aspect, cl_model], [cl_prompt_out, cl_img_out, cl_msg])
        rv_save_btn.click(save_reference_voice, [rv_up, rv_lbl], [rv_msg, rv_saved_dd])
        bg_btn.click(remove_or_replace_bg, [cl_img, bg_mode, bg_hex, bg_custom], [clean_out, clean_msg])
        up_btn.click(lambda im: upscale_4k_enhance(im, 2.0, 1.0, 1.08), cl_img, [clean_out, clean_msg])

        # Module 5: Dubber
        dub_step1_btn.click(extract_and_translate_for_dub, [dub_in, dub_target_lang, dub_hum], [dub_orig_box, dub_trans_box, dub_msg])
        dub_step2_btn.click(render_dubbed_video, [dub_in, dub_trans_box, dub_target_lang, dub_rate, dub_pitch, dub_keep_bg, dub_bg_vol, dub_lipsync, dub_subs], [dub_vid_out, dub_aud_out, dub_msg])

    return demo

_ACTIVE_TUNNELS = []

def _show_new_tab_banner(url, label="Backup New-Tab Link"):
    print(f"\n====================================================", flush=True)
    print(f"🚀 STUDIO 03 NEW-TAB LINK ({label}): {url}", flush=True)
    print(f"====================================================\n", flush=True)
    try:
        from IPython.display import display, HTML
        display(HTML(
            f'<div style="margin:12px 0;padding:16px;background:#111622;border:2px solid #f59e0b;border-radius:12px;font-family:sans-serif;">'
            f'<div style="color:#fbbf24;font-size:15px;font-weight:700;margin-bottom:6px;">🚀 AI Studio 03 Ready — Open in New Tab ({label}):</div>'
            f'<a href="{url}" target="_blank" rel="noopener" style="display:inline-block;padding:10px 18px;background:#f59e0b;color:#000000;font-weight:800;font-size:16px;border-radius:8px;text-decoration:none;">👉 Click Here to Open Studio 03</a>'
            f'<div style="margin-top:8px;color:#38bdf8;font-size:13px;word-break:break-all;">{url}</div>'
            f'</div>'
        ))
    except Exception:
        pass

def _read_proc_for_url(proc, pattern, timeout_sec=22):
    import select
    deadline = time.time() + timeout_sec
    buf = ""
    while time.time() < deadline:
        if proc.poll() is not None:
            break
        rlist, _, _ = select.select([proc.stdout], [], [], 0.3)
        if rlist:
            chunk = os.read(proc.stdout.fileno(), 4096).decode("utf-8", errors="ignore")
            if chunk:
                buf += chunk
                m = re.search(pattern, buf)
                if m:
                    return m.group(0)
    return None

def _start_public_tunnel(port=7860):
    """Multi-provider auto-tunnel: 1) Cloudflare Quick Tunnel, 2) localhost.run SSH, 3) Pinggy SSH."""
    # Provider 1: Cloudflare (trycloudflare.com)
    try:
        cf_bin = shutil.which("cloudflared")
        if not cf_bin:
            cf_path = "/kaggle/working/cloudflared" if os.path.isdir("/kaggle/working") else os.path.abspath("cloudflared")
            if not os.path.exists(cf_path) or os.path.getsize(cf_path) < 1000000:
                subprocess.run(
                    ["curl", "-sL", "-o", cf_path, "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"],
                    timeout=60, check=False
                )
            if os.path.exists(cf_path) and os.path.getsize(cf_path) > 1000000:
                os.chmod(cf_path, 0o755)
                cf_bin = cf_path
        if cf_bin:
            proc = subprocess.Popen(
                [cf_bin, "tunnel", "--protocol", "http2", "--edge-ip-version", "4", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT
            )
            url = _read_proc_for_url(proc, r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", timeout_sec=25)
            if url:
                _ACTIVE_TUNNELS.append(proc)
                _show_new_tab_banner(url, "Cloudflare Tunnel")
                return url
            proc.terminate()
    except Exception:
        pass

    # Provider 2: localhost.run (SSH reverse tunnel — zero binary download needed)
    try:
        proc = subprocess.Popen(
            ["ssh", "-o", "StrictHostKeyChecking=no", "-o", "ServerAliveInterval=30", "-R", f"80:127.0.0.1:{port}", "nokey@localhost.run"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )
        url = _read_proc_for_url(proc, r"https://(?!admin\.)[a-zA-Z0-9-]+\.(?:lhr\.life|localhost\.run)", timeout_sec=20)
        if url:
            _ACTIVE_TUNNELS.append(proc)
            _show_new_tab_banner(url, "Localhost.run Tunnel")
            return url
        proc.terminate()
    except Exception:
        pass

    # Provider 3: Pinggy (SSH reverse tunnel fallback)
    try:
        proc = subprocess.Popen(
            ["ssh", "-p", "443", "-o", "StrictHostKeyChecking=no", "-o", "ServerAliveInterval=30", "-R", f"0:127.0.0.1:{port}", "a.pinggy.io"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )
        url = _read_proc_for_url(proc, r"https://[a-zA-Z0-9-]+\.a\.free\.pinggy\.link", timeout_sec=20)
        if url:
            _ACTIVE_TUNNELS.append(proc)
            _show_new_tab_banner(url, "Pinggy Tunnel")
            return url
        proc.terminate()
    except Exception:
        pass

    print("⚠️ Auto-tunnel could not bind external URL. Check Kaggle Internet = ON.", flush=True)
    return None

def launch_studio03(share=True, debug=False, port=7860):
    import inspect
    demo = build_ui()
    launch_params = inspect.signature(demo.launch).parameters
    extra_kw = {}
    if "theme" in launch_params:
        extra_kw["theme"] = _studio_theme()
    if "css" in launch_params:
        extra_kw["css"] = CSS
    res = None
    try:
        res = demo.launch(share=share, debug=debug, server_name="0.0.0.0", server_port=port, prevent_thread_lock=True, **extra_kw)
    except Exception:
        res = demo.launch(share=False, debug=debug, server_name="0.0.0.0", server_port=port, prevent_thread_lock=True, **extra_kw)

    share_url = getattr(demo, "share_url", None) or (res[2] if isinstance(res, tuple) and len(res) >= 3 else None)
    if share_url:
        _show_new_tab_banner(share_url, "Gradio Live")
    else:
        print("🔄 Gradio share link unavailable — starting automatic backup tunnel...", flush=True)
        _start_public_tunnel(port=port)
    return res

if __name__ == "__main__":
    launch_studio03(share=True, debug=False, port=7860)
