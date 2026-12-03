#!/usr/bin/env python3
"""Pin video pipeline: Amazon product photos -> GenAIPro (Lumenon) Veo -> mp4.

For every pin in pins-100.csv the script
  1. downloads the product photos (column product_image_urls_in_upload_order),
  2. sends them as reference images together with the video prompt
     (column prompt_video_ingredients) to POST /v2/veo/ingredients-to-video,
  3. waits for the task and saves the finished vertical video.

GenAIPro (genaipro.io) now runs as Lumenon: https://docs.lumenon.ai
The API key is read from the LUMENON_API_KEY environment variable or from the
file .lumenon_key next to this script. Never commit the key.

Only the Python standard library is used: no pip install needed.

Examples:
  python3 generate_videos.py --dry-run                 # show what would be sent, spend nothing
  python3 generate_videos.py --only 4                  # one pin, to check quality and price
  python3 generate_videos.py                           # the 20 video pins
  python3 generate_videos.py --all --style people      # every pin, people version
"""

import argparse
import csv
import json
import mimetypes
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

API = os.environ.get("LUMENON_API_BASE", "https://lumenon.ai/api")
UA = "pin-video-pipeline/1.0"
HERE = Path(__file__).resolve().parent

MAX_REFS = {"veo": 3, "omni": 3, "omni_flash_1_2": 7}

PEOPLE_ACTION = (
    "a smiling woman in a cozy knit sweater (shown from the shoulders down, face mostly out of frame) "
    "picks up the products one by one, holds each toward the camera for a moment and sets it down, "
    "natural handheld UGC feel"
)
# Kostas' rule (03.12.2026): the product can never change, neither its printed text nor its colors.
PRODUCT_LOCK = (
    "PRODUCT LOCK: every product is the exact real item from its reference image and must not change "
    "in any frame. Keep its printed text, labels, logo and brand name letter for letter, in the same "
    "font, size and position; never add, remove, rewrite, translate or blur any text on the product. "
    "Keep every color of the product exactly as in the reference: no recoloring, tinting, color grading "
    "or lighting that shifts its colors. Keep its shape, proportions, materials, pattern and packaging. "
    "The product does not morph, melt or deform while it moves. Only the scene, props, camera and light around it change."
)
AUDIO_LINE = "Audio: soft calm instrumental background music only, no dialogue, no voices, no singing, no lyrics."
HAND_ACTION_RE = re.compile(r"a hand slowly places them one by one into frame", re.I)


# ---------------------------------------------------------------- helpers

def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def load_key():
    key = os.environ.get("LUMENON_API_KEY", "").strip()
    if not key and (HERE / ".lumenon_key").exists():
        key = (HERE / ".lumenon_key").read_text().strip()
    return key


def http(method, url, key=None, body=None, headers=None, timeout=120):
    h = {"User-Agent": UA}
    if key:
        h["Authorization"] = f"Bearer {key}"
    h.update(headers or {})
    for attempt in range(6):
        req = urllib.request.Request(url, data=body, method=method, headers=h)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            data = e.read()
            if e.code == 429:
                wait = int(e.headers.get("Retry-After") or 30)
                log(f"  rate limit, waiting {wait}s")
                time.sleep(wait + 1)
                continue
            if e.code >= 500 and attempt < 5:
                time.sleep(5 * (attempt + 1))
                continue
            return e.code, data
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < 5:
                time.sleep(5 * (attempt + 1))
                continue
            raise RuntimeError(f"{method} {url}: {e}")
    return 429, b'{"error":"rate limit"}'


def api_json(method, path, key, **kw):
    code, data = http(method, API + path, key, **kw)
    try:
        js = json.loads(data or b"{}")
    except ValueError:
        js = {"raw": data[:300].decode("utf-8", "replace")}
    return code, js


def multipart(fields, files):
    boundary = uuid.uuid4().hex
    out = bytearray()
    for name, value in fields.items():
        out += f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n".encode()
    for name, path in files:
        ctype = mimetypes.guess_type(str(path))[0] or "image/jpeg"
        out += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; "
                f"filename=\"{Path(path).name}\"\r\nContent-Type: {ctype}\r\n\r\n").encode()
        out += Path(path).read_bytes() + b"\r\n"
    out += f"--{boundary}--\r\n".encode()
    return bytes(out), f"multipart/form-data; boundary={boundary}"


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:60]


def image_urls(cell):
    # "1) https://... 2) https://..." -> [url, url]
    return re.findall(r"https?://\S+", cell or "")


def picked(row, n):
    """Indices (0-based) of the products used as references: --pick or the first n."""
    total = len(image_urls(row["product_image_urls_in_upload_order"]))
    idx = row.get("_pick") or list(range(total))
    return [i for i in idx if i < total][:n]


def build_prompt(row, idx, style):
    p = (row.get("prompt_video_ingredients") or "").strip()
    if "Prompt:" in p:  # drop "Ingredients / Elements: attach Images 1–3 (product photos)."
        p = p.split("Prompt:", 1)[1].strip()
    if style == "people":
        if HAND_ACTION_RE.search(p):
            p = HAND_ACTION_RE.sub(PEOPLE_ACTION, p)
        else:
            p = p.rstrip(".") + ". In frame: " + PEOPLE_ACTION + "."
    all_names = [x.strip() for x in (row.get("product_names") or "").split("|")]
    names = [all_names[i] for i in idx if i < len(all_names) and all_names[i]]
    if names:
        refs = " ".join(f"Reference {i + 1} = {n}." for i, n in enumerate(names))
        p = f"{refs} {p}"
    return p


# ---------------------------------------------------------------- pipeline

def download_refs(row, folder, idx):
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    urls = image_urls(row["product_image_urls_in_upload_order"])
    for i, url in ((k + 1, urls[k]) for k in idx):
        ext = Path(url.split("?")[0]).suffix or ".jpg"
        dst = folder / f"image{i}{ext}"
        if not dst.exists() or dst.stat().st_size == 0:
            code, data = http("GET", url, headers={"Accept": "image/*"})
            if code != 200 or not data:
                raise RuntimeError(f"photo {i} not downloaded ({code}): {url}")
            dst.write_bytes(data)
        paths.append(dst)
    return paths


def make_person(key, prompt, dst):
    """Generate a reference photo of a person once (Nano Banana Pro) and cache it."""
    if dst.exists() and dst.stat().st_size:
        return dst
    body, ctype = multipart({"prompt": prompt, "aspect_ratio": "IMAGE_ASPECT_RATIO_PORTRAIT",
                             "number_of_images": "1", "model": "nano_banana_pro"}, [])
    code, js = api_json("POST", "/v2/veo/create-image", key, body=body, headers={"Content-Type": ctype})
    if code not in (200, 201, 202):
        raise RuntimeError(f"person image failed {code}: {js}")
    task_id = js.get("id") or (js.get("histories") or [{}])[0].get("id")
    res = wait_task(key, task_id, 10, 600)
    if res.get("status") != "completed" or not res.get("file_urls"):
        raise RuntimeError(f"person image failed: {res.get('error')}")
    code, data = http("GET", res["file_urls"][0], timeout=300)
    dst.write_bytes(data)
    return dst


def submit(key, refs, prompt, args):
    if "PRODUCT LOCK:" not in prompt:  # always, also for a custom --prompt
        prompt = prompt.rstrip() + " " + PRODUCT_LOCK
    if "Audio:" not in prompt:  # Veo invents sound; voices often trip its audio safety filter
        prompt = prompt.rstrip() + " " + AUDIO_LINE
    fields = {
        "prompt": prompt,
        "aspect_ratio": "VIDEO_ASPECT_RATIO_PORTRAIT",
        "number_of_videos": str(args.videos),
        "model": args.model,
    }
    if args.model == "veo":
        if args.upscale:
            fields["upscale_resolution"] = args.upscale
    else:
        fields["duration"] = str(args.duration)
        fields["resolution"] = args.resolution
    body, ctype = multipart(fields, [("reference_images", p) for p in refs])
    code, js = api_json("POST", "/v2/veo/ingredients-to-video", key, body=body,
                        headers={"Content-Type": ctype}, timeout=300)
    if code not in (200, 201, 202):
        raise RuntimeError(f"create failed {code}: {js}")
    hist = js.get("histories") or [js]
    return hist[0]["id"]


def wait_task(key, task_id, poll, max_wait):
    t0 = time.time()
    while time.time() - t0 < max_wait:
        code, js = api_json("GET", f"/v2/veo/tasks/{task_id}", key)
        if code == 200 and js.get("status") in ("completed", "failed"):
            return js
        time.sleep(poll)
    return {"status": "timeout", "error": f"no result after {max_wait}s"}


def save_videos(urls, base):
    saved = []
    for i, url in enumerate(urls):
        dst = base.with_name(base.name + (f"-{i + 1}" if len(urls) > 1 else "") + ".mp4")
        code, data = http("GET", url, timeout=600)
        if code == 200 and data:
            dst.write_bytes(data)
            saved.append(str(dst))
    return saved


def process(row, key, args, state, lock_save):
    order = row["order"]
    name = f"{int(order):03d}-{slug(row['title'])}" + ("-people" if args.style == "people" else "") \
        + ("-person" if args.person else "") \
        + ("" if args.model == "veo" else f"-{args.model}")
    st = state.get(name, {})
    if st.get("status") == "done" and not args.force:
        log(f"#{order} already done, skip")
        return
    n_refs = MAX_REFS[args.model] - (1 if args.person else 0)
    idx = picked(row, n_refs)
    refs = download_refs(row, args.out / "refs" / f"{int(order):03d}", idx)
    prompt = build_prompt(row, idx, args.style)
    if args.prompt:
        prompt = args.prompt
    if args.person:
        if args.dry_run:
            log(f"#{order} person image prompt: {args.person}")
        else:
            refs = [make_person(key, args.person, args.out / "refs" / f"{int(order):03d}" / "person.png")] + refs
    if args.dry_run:
        log(f"#{order} {row['title']}\n    refs: {[p.name for p in refs]}\n    prompt: {prompt}\n")
        return
    task_id = st.get("task_id") if st.get("status") == "submitted" else None
    if not task_id:
        task_id = submit(key, refs, prompt, args)
        state[name] = {"status": "submitted", "task_id": task_id, "prompt": prompt}
        lock_save()
        log(f"#{order} sent, task {task_id}")
    res = wait_task(key, task_id, args.poll, args.max_wait)
    if res.get("status") == "completed" and res.get("file_urls"):
        files = save_videos(res["file_urls"], args.out / "videos" / name)
        state[name] = {"status": "done", "task_id": task_id, "files": files,
                       "file_urls": res["file_urls"], "prompt": prompt}
        log(f"#{order} ready: {', '.join(files)}")
    elif res.get("status") == "timeout":
        log(f"#{order} still processing, run the script again later to pick it up")
    else:
        state[name] = {"status": "failed", "task_id": task_id, "error": res.get("error"), "prompt": prompt}
        log(f"#{order} failed: {res.get('error')} (credits are refunded by the service)")
    lock_save()


def credits(key):
    code, js = api_json("GET", "/v2/veo/credits", key)
    if code != 200 or not isinstance(js, list):
        return None
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    return sum((p.get("quota", 0) - p.get("used", 0)) for p in js
               if not p.get("expires_at") or p["expires_at"] > now) / 100


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, default=HERE / "pins-100.csv")
    ap.add_argument("--out", type=Path, default=HERE / "output")
    ap.add_argument("--all", action="store_true", help="all pins, not only the video ones")
    ap.add_argument("--only", help="pin numbers (column order), e.g. 4,9,14")
    ap.add_argument("--person", help="prompt for a generated person photo, added as the first reference")
    ap.add_argument("--prompt", help="video prompt that replaces the one from the CSV (use with --only)")
    ap.add_argument("--pick", help="which products of a pin to use, e.g. '33:1,2,3;40:1,3,4' (1-based)")
    ap.add_argument("--limit", type=int, help="process at most N pins")
    ap.add_argument("--style", choices=["products", "people"], default="products",
                    help="people = a person shows the products instead of a hand")
    ap.add_argument("--model", choices=list(MAX_REFS), default="veo",
                    help="veo = Veo 3.1 (up to 3 photos); omni_flash_1_2 = up to 7 photos, 3-15 s")
    ap.add_argument("--duration", type=int, default=10, help="seconds, Omni models only")
    ap.add_argument("--resolution", default="1080p", help="Omni models only")
    ap.add_argument("--upscale", default="1080p", help="Veo only: 1080p or empty")
    ap.add_argument("--videos", type=int, default=1, help="variants per pin (1-4)")
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--poll", type=int, default=20)
    ap.add_argument("--max-wait", type=int, default=1800)
    ap.add_argument("--force", action="store_true", help="regenerate pins that are already done")
    ap.add_argument("--dry-run", action="store_true", help="download photos and print prompts, no API calls")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.csv, encoding="utf-8-sig")))
    if args.only:
        wanted = {x.strip() for x in args.only.split(",")}
        rows = [r for r in rows if r["order"] in wanted]
    elif not args.all:
        rows = [r for r in rows if r["type"].lower().startswith("видео")]
    if args.limit:
        rows = rows[: args.limit]
    for part in filter(None, (args.pick or "").split(";")):
        pin, nums = part.split(":")
        for r in rows:
            if r["order"] == pin.strip():
                r["_pick"] = [int(x) - 1 for x in nums.split(",")]
    if not rows:
        sys.exit("no pins selected")

    key = load_key()
    if not key and not args.dry_run:
        sys.exit("no API key: export LUMENON_API_KEY=... or put it in tools/pin-video/.lumenon_key")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "videos").mkdir(exist_ok=True)
    state_file = args.out / "state.json"
    state = json.loads(state_file.read_text()) if state_file.exists() else {}

    lock = threading.Lock()

    def save_state():
        with lock:
            _save()

    initial = json.loads(json.dumps(state))

    def _save():
        # merge with what other runs wrote meanwhile, so parallel runs don't erase each other
        disk = json.loads(state_file.read_text()) if state_file.exists() else {}
        mine = {k for k, v in state.items() if v != initial.get(k)}  # entries this run changed
        disk.update({k: state[k] for k in mine if k in state})
        others = {k: v for k, v in disk.items() if k not in mine}
        state.update(others)
        initial.update(json.loads(json.dumps(others)))
        tmp = state_file.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(disk, ensure_ascii=False, indent=1))
        tmp.replace(state_file)

    before = None
    if not args.dry_run:
        code, me = api_json("GET", "/v2/me", key)
        if code != 200:
            sys.exit(f"API key rejected ({code}): {me}")
        before = credits(key)
        log(f"Veo credits available: {before}")

    log(f"pins: {len(rows)}, model {args.model}, style {args.style}")
    with ThreadPoolExecutor(max_workers=1 if args.dry_run else args.parallel) as pool:
        futures = [pool.submit(process, r, key, args, state, save_state) for r in rows]
        for f, r in zip(futures, rows):
            try:
                f.result()
            except Exception as e:  # keep going with the other pins
                log(f"#{r['order']} error: {e}")

    if before is not None:
        after = credits(key)
        log(f"Veo credits: {before} -> {after}")
    done = sum(1 for v in state.values() if v.get("status") == "done")
    log(f"done: {done} videos in {args.out / 'videos'}")


if __name__ == "__main__":
    main()
