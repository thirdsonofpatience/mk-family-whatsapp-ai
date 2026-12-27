"""Распознавание голосовых сообщений (RU/KZ/смешанный) через нативный Gemini Audio или OpenAI Whisper."""

from __future__ import annotations

import base64
from typing import Any

import httpx

from config import get_settings


def _clean_mime(mime_type: str) -> str:
    base = (mime_type or "audio/ogg").split(";")[0].strip().lower()
    if base in ("audio/opus", "application/ogg"):
        return "audio/ogg"
    return base or "audio/ogg"


def transcribe_audio(audio_bytes: bytes, mime_type: str = "audio/ogg") -> dict[str, Any]:
    """Расшифровывает голосовое сообщение RU/KZ в текст."""
    if not audio_bytes:
        return {"ok": False, "error": "Пустой аудиофайл."}

    settings = get_settings()
    clean_mime = _clean_mime(mime_type)

    # 1. Нативный Gemini Audio (поддерживает и AQ.-ключи, и AIza-ключи!)
    if settings.gemini_api_key.strip() and not settings.openai_api_key.strip():
        model = settings.llm_model.strip() or "gemini-3.5-flash-lite"
        if model == "gpt-4o-mini":
            model = "gemini-3.5-flash-lite"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers = {
            "x-goog-api-key": settings.gemini_api_key.strip(),
            "Content-Type": "application/json",
        }
        b64 = base64.b64encode(audio_bytes).decode("ascii")
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"inlineData": {"mimeType": clean_mime, "data": b64}},
                        {
                            "text": (
                                "Дословно расшифруй это голосовое сообщение клиента ресторана MK Family "
                                "(возможен русский, казахский или смесь языков, числа в тенге, названия блюд). "
                                "Верни ТОЛЬКО расшифрованный текст без кавычек и комментариев."
                            )
                        },
                    ],
                }
            ],
            "generationConfig": {"temperature": 0.0},
        }
        try:
            with httpx.Client(timeout=settings.llm_timeout_sec) as client:
                resp = client.post(url, headers=headers, json=payload)
                if resp.status_code >= 400:
                    return {"ok": False, "error": f"Gemini Audio HTTP {resp.status_code}: {resp.text[:250]}"}
                data = resp.json()
                cands = data.get("candidates") or []
                parts = (cands[0].get("content") or {}).get("parts") or [] if cands else []
                text = " ".join(p.get("text", "") for p in parts if p.get("text")).strip()
                if not text:
                    return {"ok": False, "error": "Не удалось распознать речь в аудио."}
                return {"ok": True, "transcript": text, "provider": f"gemini:{model}"}
        except Exception as exc:
            return {"ok": False, "error": str(exc)[:200]}

    # 2. OpenAI Whisper fallback (если задан OPENAI_API_KEY)
    if settings.openai_api_key.strip():
        ext = "webm" if "webm" in clean_mime else ("mp3" if "mpeg" in clean_mime else "ogg")
        url = f"{settings.active_llm_base_url}/audio/transcriptions"
        try:
            with httpx.Client(timeout=settings.llm_timeout_sec) as client:
                resp = client.post(
                    url,
                    headers={"Authorization": f"Bearer {settings.openai_api_key.strip()}"},
                    data={"model": "whisper-1"},
                    files={"file": (f"voice.{ext}", audio_bytes, clean_mime)},
                )
                if resp.status_code >= 400:
                    return {"ok": False, "error": f"Whisper HTTP {resp.status_code}: {resp.text[:250]}"}
                text = (resp.json().get("text") or "").strip()
                return {"ok": True, "transcript": text, "provider": "openai:whisper-1"} if text else {"ok": False, "error": "Пустая расшифровка"}
        except Exception as exc:
            return {"ok": False, "error": str(exc)[:200]}

    return {"ok": False, "error": "Для голосовых сообщений задайте GEMINI_API_KEY или OPENAI_API_KEY в .env."}
