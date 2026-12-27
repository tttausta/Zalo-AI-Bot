import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
import inspect
import io
import os
import re
import threading
import time
import traceback
from PIL import Image
import requests
from requests.adapters import HTTPAdapter
from flask import Flask, request
from google import genai
from google.genai import types
from zalo_bot import Bot, Update
from zalo_bot.ext import Dispatcher, CommandHandler, MessageHandler, filters

ZALO_TOKEN = os.environ.get("ZALO_BOT_TOKEN", "").strip()
GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
WEBHOOK_URL = os.environ.get("WEBHOOK_URL", "").strip()
WEBHOOK_SECRET = os.environ.get("WEBHOOK_SECRET", "zalo-bot-secret-token").strip()
AUTO_SET_WEBHOOK = os.environ.get("AUTO_SET_WEBHOOK", "true").lower() == "true"

if not ZALO_TOKEN:
    raise ValueError("Thiếu biến môi trường ZALO_BOT_TOKEN")
if not GEMINI_KEY:
    raise ValueError("Thiếu biến môi trường GEMINI_API_KEY")

bot = Bot(token=ZALO_TOKEN)
ai_client = genai.Client(api_key=GEMINI_KEY)

# Tái sử dụng HTTP connection pool để giảm TCP/TLS handshake khi tải ảnh
_http_session = requests.Session()
_http_adapter = HTTPAdapter(pool_connections=16, pool_maxsize=32)
_http_session.mount("http://", _http_adapter)
_http_session.mount("https://", _http_adapter)
_image_executor = ThreadPoolExecutor(max_workers=4)

# Ưu tiên tốc độ phản hồi nhanh, giữ model 3.5 và các model có sẵn
MODEL_35_LITE = os.environ.get("GEMINI_MODEL_LITE", "gemini-3.5-flash-lite").strip()
MODELS_LIGHT = [
    m.strip()
    for m in os.environ.get(
        "GEMINI_MODELS_LIGHT",
        f"{MODEL_35_LITE},gemini-4-neon,gemini-helium,gemini-3.8-flash",
    ).split(",")
    if m.strip()
]
MODELS_HARD = [
    m.strip()
    for m in os.environ.get(
        "GEMINI_MODELS_HARD",
        f"gemini-4-neon,gemini-helium,{MODEL_35_LITE},gemini-4-carbon,gemini-3.8-flash",
    ).split(",")
    if m.strip()
]

# Không cắt giảm lịch sử lưu trong mỗi cuộc trò chuyện
MAX_ACTIVE_CHATS = int(os.environ.get("MAX_ACTIVE_CHATS", "500"))
MAX_IMAGE_BYTES = int(os.environ.get("MAX_IMAGE_BYTES", str(12 * 1024 * 1024)))
MAX_IMAGE_SIDE = int(os.environ.get("MAX_IMAGE_SIDE", "1600"))
IMAGE_DEBUG_LOG = os.environ.get("IMAGE_DEBUG_LOG", "false").lower() == "true"

BOT_NAME = os.environ.get("BOT_NAME", "Thouser").strip()

SYSTEM_INSTRUCTION = (
    f"Tên của bạn là {BOT_NAME}. Bạn giao tiếp tự nhiên, thoải mái, lanh lợi và hơi tấu hài trên Zalo. "
    "QUY TẮC BẮT BUỘC:\n"
    "1. Tuyệt đối KHÔNG nhắc đến tên 'Gemini' hay tự nhận mình là Gemini trong bất kỳ câu trả lời nào.\n"
    "2. Trả lời trực tiếp vào trọng tâm, KHÔNG dài dòng, lan man hay mở đầu rườm rà.\n"
    "3. Câu hỏi đơn giản trả lời ngắn gọn, súc tích; nhiệm vụ khó giải quyết rõ ràng, đủ ý nhưng gọn.\n"
    "4. Quan sát và học cách nói chuyện, cách xưng hô, sắc thái vui vẻ của các thành viên trong nhóm "
    "từ lịch sử trò chuyện để hòa nhập, giao tiếp thoải mái và tấu hài tự nhiên cùng cả nhóm."
)

# Lưu đầy đủ lịch sử theo chat_id: chat_id -> {"updated_at": float, "history": [...]}
chat_states = {}
# Lưu tạm raw webhook JSON theo thread hiện tại để đọc ảnh chính xác từ payload Zalo
_thread_raw_payload = threading.local()
app = Flask(__name__)


def sanitize_reply(text: str) -> str:
    if not text:
        return text
    cleaned = re.sub(
        r"\bgemini(?:\s*[-_ ]?\d+(?:\.\d+)?(?:\s*(?:pro|flash|lite|ultra|nano))*)?\b",
        BOT_NAME,
        text,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"^\[[^\]]+\]\s*", "", cleaned).strip()
    return cleaned


def is_complex_task(text: str) -> bool:
    lowered = text.lower()
    if len(text) > 300:
        return True
    hard_keywords = [
        "code", "lập trình", "chương trình", "hàm", "bug", "lỗi", "thuật toán", "tính toán",
        "phân tích", "so sánh", "thiết kế", "kiến trúc", "giải thích chi tiết", "bài toán",
        "chứng minh", "tối ưu", "viết giúp", "tạo script", "công thức", "mạch", "plc", "esp32",
    ]
    return any(kw in lowered for kw in hard_keywords)


def get_or_init_state(chat_id: str) -> dict:
    state = chat_states.get(chat_id)
    if state is None:
        if len(chat_states) >= MAX_ACTIVE_CHATS:
            oldest_cid = min(chat_states.keys(), key=lambda k: chat_states[k].get("updated_at", 0))
            chat_states.pop(oldest_cid, None)
        state = {
            "updated_at": time.time(),
            "history": [],
        }
        chat_states[chat_id] = state
    state["updated_at"] = time.time()
    return state


def extract_sender_id(update: Update):
    msg = getattr(update, "message", None)
    user = (
        getattr(update, "effective_user", None)
        or getattr(msg, "from_user", None)
        or getattr(msg, "sender", None)
    )
    if user is not None:
        uid = getattr(user, "id", None)
        if uid is not None:
            return str(uid)
    return None


def run_async_or_sync(value):
    if inspect.isawaitable(value):
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop and loop.is_running():
            result_box = {}
            err_box = {}
            captured_raw = getattr(_thread_raw_payload, "data", None)

            def _runner():
                _thread_raw_payload.data = captured_raw
                try:
                    result_box["res"] = asyncio.run(value)
                except Exception as exc:
                    err_box["err"] = exc
                finally:
                    _thread_raw_payload.data = None

            t = threading.Thread(target=_runner)
            t.start()
            t.join()
            if "err" in err_box:
                raise err_box["err"]
            return result_box.get("res")
        return asyncio.run(value)
    return value


def get_chat_id(update: Update) -> str:
    msg = getattr(update, "message", None)
    chat = getattr(msg, "chat", None) if msg else None
    if chat is not None and getattr(chat, "id", None) is not None:
        return str(chat.id)

    for attr in ("group_id", "thread_id", "conversation_id"):
        val = getattr(msg, attr, None) or getattr(chat, attr, None)
        if val is not None:
            return str(val)

    sender_id = extract_sender_id(update)
    if sender_id:
        return sender_id

    return "default"


def send_reply(update: Update, text: str):
    if update and getattr(update, "message", None):
        run_async_or_sync(update.message.reply_text(text))


def detect_image_mime_type(data: bytes, hint: str = "") -> str:
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"

    hint_lower = (hint or "").lower()
    if "png" in hint_lower:
        return "image/png"
    if "webp" in hint_lower:
        return "image/webp"
    if "jpg" in hint_lower or "jpeg" in hint_lower or "image" in hint_lower:
        return "image/jpeg"
    return ""


def _optimize_image_for_ai(data: bytes, mime: str) -> tuple[bytes, str]:
    """Dùng Pillow chuẩn hóa & thu gọn kích thước ảnh lớn để gửi AI nhanh hơn."""
    if not data:
        return b"", ""
    try:
        with Image.open(io.BytesIO(data)) as img:
            fmt = (img.format or "").upper()
            if fmt == "JPEG":
                out_mime = "image/jpeg"
            elif fmt == "PNG":
                out_mime = "image/png"
            elif fmt == "WEBP":
                out_mime = "image/webp"
            else:
                out_mime = mime or "image/jpeg"

            # Chỉ resize nếu vượt ngưỡng để giữ độ nét cho OCR/phân tích kỹ thuật
            w, h = img.size
            max_side = max(w, h)
            resized = False
            if max_side > MAX_IMAGE_SIDE:
                scale = MAX_IMAGE_SIDE / float(max_side)
                img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
                resized = True

            # Nếu ảnh đã nhỏ và đúng định dạng thì giữ nguyên bytes gốc để tiết kiệm CPU
            if not resized and len(data) <= 2 * 1024 * 1024 and out_mime in {"image/jpeg", "image/png", "image/webp"}:
                return data, out_mime

            buf = io.BytesIO()
            if out_mime == "image/png":
                img.save(buf, format="PNG", optimize=True)
            elif out_mime == "image/webp":
                img.save(buf, format="WEBP", quality=85)
            else:
                if img.mode in ("RGBA", "LA", "P"):
                    img = img.convert("RGB")
                img.save(buf, format="JPEG", quality=85, optimize=True)
                out_mime = "image/jpeg"
            return buf.getvalue(), out_mime
    except Exception:
        return data, mime


def _decode_base64_image(raw_str: str) -> tuple[bytes, str]:
    s = (raw_str or "").strip()
    mime_hint = ""
    if s.startswith("data:image/"):
        header, _, b64_part = s.partition(",")
        mime_hint = header.split(";")[0].replace("data:", "").strip()
        s = b64_part
    if len(s) < 128 or not re.fullmatch(r"[A-Za-z0-9+/=\r\n]+", s):
        return b"", ""
    try:
        decoded = base64.b64decode(s, validate=False)[:MAX_IMAGE_BYTES]
        mime = detect_image_mime_type(decoded, mime_hint)
        if mime in {"image/jpeg", "image/png", "image/webp"}:
            return _optimize_image_for_ai(decoded, mime)
    except Exception:
        pass
    return b"", ""


def _collect_media_from_any(obj, urls: list, file_ids: list, inline_images: list, visited: set, depth: int = 0):
    if obj is None or depth > 8:
        return

    if isinstance(obj, str):
        s = obj.strip()
        if s.startswith(("http://", "https://")):
            urls.append(s)
        elif s.startswith("data:image/"):
            decoded, mime = _decode_base64_image(s)
            if decoded and mime:
                inline_images.append((decoded, mime))
        return

    if isinstance(obj, (bytes, bytearray)):
        raw = bytes(obj)[:MAX_IMAGE_BYTES]
        mime = detect_image_mime_type(raw)
        if mime in {"image/jpeg", "image/png", "image/webp"}:
            opt_raw, opt_mime = _optimize_image_for_ai(raw, mime)
            if opt_raw and opt_mime:
                inline_images.append((opt_raw, opt_mime))
        return

    if isinstance(obj, dict):
        obj_id = id(obj)
        if obj_id in visited:
            return
        visited.add(obj_id)

        for k, v in obj.items():
            key_str = str(k).lower()
            if isinstance(v, str) and v.strip():
                val_s = v.strip()
                if val_s.startswith(("http://", "https://")) and any(
                    t in key_str for t in ("url", "photo", "image", "img", "pic", "file", "link", "path", "src")
                ):
                    urls.append(val_s)
                elif "file_id" in key_str or key_str in {"photo_id", "image_id", "media_id"}:
                    file_ids.append(val_s)
                elif any(t in key_str for t in ("base64", "image_data", "photo_data")):
                    decoded, mime = _decode_base64_image(val_s)
                    if decoded and mime:
                        inline_images.append((decoded, mime))
            else:
                _collect_media_from_any(v, urls, file_ids, inline_images, visited, depth + 1)
        return

    if isinstance(obj, (list, tuple, set)):
        for item in obj:
            _collect_media_from_any(item, urls, file_ids, inline_images, visited, depth + 1)
        return

    # Đối tượng Python của zalo_bot
    obj_id = id(obj)
    if obj_id in visited:
        return
    visited.add(obj_id)

    for attr in dir(obj):
        if attr.startswith("_"):
            continue
        try:
            val = getattr(obj, attr)
        except Exception:
            continue
        if callable(val):
            continue
        attr_l = attr.lower()
        if isinstance(val, str) and val.strip():
            val_s = val.strip()
            if val_s.startswith(("http://", "https://")) and any(
                t in attr_l for t in ("url", "photo", "image", "img", "pic", "file", "link", "path")
            ):
                urls.append(val_s)
            elif "file_id" in attr_l or attr_l in {"photo_id", "image_id"}:
                file_ids.append(val_s)
        elif isinstance(val, (dict, list, tuple, bytes, bytearray)) or hasattr(val, "__dict__"):
            _collect_media_from_any(val, urls, file_ids, inline_images, visited, depth + 1)


def _resolve_file_id_to_url(file_id: str) -> str:
    if not file_id:
        return ""
    try:
        api_url = f"https://bot-api.zaloplatforms.com/bot{ZALO_TOKEN}/getFile"
        resp = _http_session.get(api_url, params={"file_id": file_id}, timeout=10)
        if resp.ok:
            data = resp.json()
            result = data.get("result") or data.get("data") or {}
            path = result.get("file_path") or result.get("url") or result.get("file_url") or ""
            if path:
                if path.startswith(("http://", "https://")):
                    return path
                return f"https://bot-api.zaloplatforms.com/file/bot{ZALO_TOKEN}/{path.lstrip('/')}"
    except Exception as e:
        if IMAGE_DEBUG_LOG:
            print(f"[ZALO GET_FILE API ERROR] {type(e).__name__}: {e}", flush=True)
    return ""


def _fetch_image_bytes(url: str) -> tuple[bytes, str]:
    header_variants = [
        {"User-Agent": "Mozilla/5.0"},
        {"Authorization": f"Bearer {ZALO_TOKEN}", "User-Agent": "Mozilla/5.0"},
    ]
    for headers in header_variants:
        try:
            resp = _http_session.get(url, headers=headers, timeout=15)
            if not resp.ok:
                continue
            raw = resp.content[:MAX_IMAGE_BYTES]
            if not raw:
                continue
            ctype = resp.headers.get("Content-Type", "")
            mime = detect_image_mime_type(raw, f"{url} {ctype}")
            # Nếu tải được file nhị phân không phải HTML/JSON và có đuôi ảnh phổ biến thì coi là ảnh
            if not mime and "text/html" not in ctype.lower() and "application/json" not in ctype.lower():
                if any(ext in url.lower() for ext in (".jpg", ".jpeg", ".png", ".webp")) or "image" in ctype.lower():
                    mime = "image/jpeg"
            if mime in {"image/jpeg", "image/png", "image/webp"}:
                return _optimize_image_for_ai(raw, mime)
        except Exception as e:
            if IMAGE_DEBUG_LOG:
                print(f"[ZALO IMAGE FETCH WARN] {url} -> {type(e).__name__}: {e}", flush=True)
    return b"", ""


def extract_images_from_update(update: Update) -> list[tuple[bytes, str]]:
    raw_payload = getattr(_thread_raw_payload, "data", None)
    urls = []
    file_ids = []
    inline_images = []
    visited = set()

    if raw_payload is not None:
        _collect_media_from_any(raw_payload, urls, file_ids, inline_images, visited)
    _collect_media_from_any(getattr(update, "message", None), urls, file_ids, inline_images, visited)

    unique_file_ids = list(dict.fromkeys(file_ids))[:4]
    if unique_file_ids:
        resolved_futures = [_image_executor.submit(_resolve_file_id_to_url, fid) for fid in unique_file_ids]
        for fut in resolved_futures:
            resolved = fut.result()
            if resolved:
                urls.append(resolved)

    unique_urls = list(dict.fromkeys(urls))[:6]
    if IMAGE_DEBUG_LOG:
        print(f"[ZALO PHOTO DEBUG] urls={unique_urls} | file_ids={unique_file_ids}", flush=True)

    images = list(inline_images[:4])
    if len(images) < 4 and unique_urls:
        fetch_futures = [_image_executor.submit(_fetch_image_bytes, u) for u in unique_urls]
        for fut in fetch_futures:
            raw, mime = fut.result()
            if raw and mime:
                images.append((raw, mime))
                if len(images) >= 4:
                    break
    return images


def build_contents(state: dict, new_user_text: str, images: list[tuple[bytes, str]] | None = None):
    history = state.get("history", [])
    contents = [{"role": item["role"], "parts": [{"text": item["text"]}]} for item in history]

    current_parts = []
    if images:
        for raw_bytes, mime_type in images:
            current_parts.append(types.Part.from_bytes(data=raw_bytes, mime_type=mime_type))
    if new_user_text:
        current_parts.append(types.Part.from_text(text=new_user_text))

    contents.append({"role": "user", "parts": current_parts})
    return contents


def generate_ai_reply_auto(
    chat_id: str,
    user_text: str,
    images: list[tuple[bytes, str]] | None = None,
) -> str:
    state = get_or_init_state(chat_id)
    effective_prompt = user_text or (
        "Hãy xem, phân tích/tra cứu nội dung ảnh này và trả lời ngắn gọn, trực tiếp."
    )
    contents = build_contents(state, effective_prompt, images=images)
    is_hard = is_complex_task(effective_prompt) or bool(images)
    candidate_models = MODELS_HARD if is_hard else MODELS_LIGHT
    last_err = None

    max_tokens = 1200 if is_hard else 512
    for model_name in candidate_models:
        try:
            response = ai_client.models.generate_content(
                model=model_name,
                contents=contents,
                config={
                    "system_instruction": SYSTEM_INSTRUCTION,
                    "max_output_tokens": max_tokens,
                },
            )
            raw_text = (getattr(response, "text", None) or "").strip()
            reply_text = sanitize_reply(raw_text)
            if reply_text:
                history = state["history"]
                history_note = (
                    f"{effective_prompt} [Đã gửi {len(images)} ảnh]" if images else effective_prompt
                )
                history.append({"role": "user", "text": history_note})
                history.append({"role": "model", "text": reply_text})
                return reply_text
        except Exception as e:
            last_err = f"{model_name}: {type(e).__name__}: {e}"
            print(f"[AUTO AI FALLBACK] {last_err}", flush=True)
            continue

    return sanitize_reply(
        f"{BOT_NAME} đang hơi khựng nhẹ, thử nhắn lại giúp mình sau ít giây hoặc gõ /reset nhé. ({last_err})"
    )


def start(update: Update, context):
    send_reply(
        update,
        f"Mình là {BOT_NAME}. Cứ nhắn tự nhiên đi, cần gì nhắn thẳng, cần làm mới mạch chuyện thì gõ /reset.",
    )


def reset_chat(update: Update, context):
    chat_id = get_chat_id(update)
    chat_states.pop(chat_id, None)
    send_reply(update, f"Đã reset mạch chat. {BOT_NAME} sẵn sàng tiếp chiêu mới!")


def _reply_chunked(update: Update, reply_text: str):
    chunk_size = 1800
    for i in range(0, len(reply_text), chunk_size):
        send_reply(update, reply_text[i : i + chunk_size])


def handle_message(update: Update, context):
    if not update or not getattr(update, "message", None):
        return

    msg = update.message
    user_text = (getattr(msg, "text", None) or getattr(msg, "caption", None) or "").strip()
    images = extract_images_from_update(update)

    if not user_text and not images:
        return

    chat_id = get_chat_id(update)
    reply_text = generate_ai_reply_auto(chat_id, user_text, images=images)
    _reply_chunked(update, reply_text)


def handle_photo(update: Update, context):
    if not update or not getattr(update, "message", None):
        return

    msg = update.message
    user_text = (getattr(msg, "caption", None) or getattr(msg, "text", None) or "").strip()
    images = extract_images_from_update(update)

    if not images:
        if user_text:
            chat_id = get_chat_id(update)
            reply_text = generate_ai_reply_auto(chat_id, user_text, images=None)
            _reply_chunked(update, reply_text)
        else:
            send_reply(
                update,
                f"{BOT_NAME} chưa đọc được file ảnh này (hỗ trợ JPG, PNG, WEBP). Bạn thử gửi lại ảnh nhé.",
            )
        return

    chat_id = get_chat_id(update)
    reply_text = generate_ai_reply_auto(chat_id, user_text, images=images)
    _reply_chunked(update, reply_text)


dispatcher = Dispatcher(bot, None, workers=0)
dispatcher.add_handler(CommandHandler("start", start))
dispatcher.add_handler(CommandHandler("reset", reset_chat))
if hasattr(filters, "PHOTO"):
    dispatcher.add_handler(MessageHandler(filters.PHOTO, handle_photo))
dispatcher.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))


def register_webhook_with_retry(url: str, secret_token: str, retries: int = 3, timeout: int = 30):
    if not url:
        return False, "Chưa cấu hình biến môi trường WEBHOOK_URL"

    api_url = f"https://bot-api.zaloplatforms.com/bot{ZALO_TOKEN}/setWebhook"
    payload = {"url": url, "secret_token": secret_token}
    last_error = ""

    for attempt in range(1, retries + 1):
        try:
            resp = requests.post(api_url, json=payload, timeout=timeout)
            return resp.ok, f"Lần {attempt} -> HTTP {resp.status_code}: {resp.text}"
        except Exception as e:
            last_error = f"Lần {attempt} -> {type(e).__name__}: {e}"
            if attempt < retries:
                time.sleep(2 * attempt)

    return False, f"Thất bại sau {retries} lần thử ({last_error})"


@app.route("/", methods=["GET"])
def index():
    return f"{BOT_NAME} AI Bot is running!", 200


@app.route("/webhook", methods=["POST"])
def webhook():
    try:
        data = request.get_json(silent=True)
        if not data:
            return "ok", 200

        _thread_raw_payload.data = data
        try:
            update = Update.de_json(data, bot)
            if update is not None:
                # Nếu là tin nhắn không có .text (ví dụ gửi ảnh) và filters.PHOTO không bắt kịp, vẫn gọi xử lý ảnh
                msg = getattr(update, "message", None)
                if msg is not None and not getattr(msg, "text", None):
                    handle_photo(update, None)
                else:
                    run_async_or_sync(dispatcher.process_update(update))
        finally:
            _thread_raw_payload.data = None
        return "ok", 200
    except Exception as e:
        print(f"[WEBHOOK ERROR] {type(e).__name__}: {e}", flush=True)
        traceback.print_exc()
        return "ok", 200


@app.route("/set-webhook", methods=["GET"])
def set_webhook_route():
    ok, detail = register_webhook_with_retry(WEBHOOK_URL, WEBHOOK_SECRET)
    status_code = 200 if ok else 500
    return detail, status_code


def _auto_setup_webhook_background():
    if AUTO_SET_WEBHOOK and WEBHOOK_URL:
        time.sleep(3)
        ok, detail = register_webhook_with_retry(WEBHOOK_URL, WEBHOOK_SECRET)
        print(f"[AUTO WEBHOOK] ok={ok} | {detail}", flush=True)


threading.Thread(target=_auto_setup_webhook_background, daemon=True).start()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8443))
    app.run(host="0.0.0.0", port=port)
