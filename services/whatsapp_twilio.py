"""Официальный адаптер Twilio WhatsApp Sandbox (TwiML + HMAC-SHA1 подпись + REST)."""

from __future__ import annotations

import base64
import hashlib
import hmac
from typing import Any
from urllib.parse import quote
from xml.sax.saxutils import escape

import httpx

from config import get_settings


def split_whatsapp_message(text: str, max_len: int = 1550) -> list[str]:
    """Разбивает длинный ответ по абзацам, чтобы Twilio не обрезал сообщение (>1600 симв.)."""
    clean = (text or "").strip()
    if len(clean) <= max_len:
        return [clean]
    chunks: list[str] = []
    cur = ""
    for para in clean.split("\n\n"):
        if len(cur) + len(para) + 2 <= max_len:
            cur = f"{cur}\n\n{para}".strip()
        else:
            if cur:
                chunks.append(cur)
            while len(para) > max_len:
                chunks.append(para[:max_len])
                para = para[max_len:]
            cur = para
    if cur:
        chunks.append(cur)
    return chunks


def build_twiml_response(text: str) -> str:
    """Формирует валидный XML TwiML ответ для Twilio Webhook."""
    parts = split_whatsapp_message(text)
    msgs_xml = "".join(f"<Message>{escape(p)}</Message>" for p in parts)
    return f'<?xml version="1.0" encoding="UTF-8"?><Response>{msgs_xml}</Response>'


def validate_twilio_signature(url: str, form_params: dict[str, Any], signature_header: str) -> bool:
    """Проверка официальной подписи X-Twilio-Signature (HMAC-SHA1)."""
    settings = get_settings()
    if not settings.twilio_validate_signature:
        return True
    token = settings.twilio_auth_token.strip()
    if not token or not signature_header:
        return False
    data = url
    for key in sorted(form_params.keys()):
        data += f"{key}{form_params[key]}"
    digest = hmac.new(token.encode("utf-8"), data.encode("utf-8"), hashlib.sha1).digest()
    expected = base64.b64encode(digest).decode("utf-8")
    return hmac.compare_digest(expected, signature_header.strip())


async def send_twilio_message(to_whatsapp: str, body: str) -> dict[str, Any]:
    """Отправка исходящего сообщения через официальный Twilio REST API (опционально)."""
    settings = get_settings()
    if not (settings.twilio_account_sid and settings.twilio_auth_token):
        return {"ok": False, "error": "TWILIO_ACCOUNT_SID/AUTH_TOKEN не заданы."}
    url = f"https://api.twilio.com/2010-04-01/Accounts/{settings.twilio_account_sid}/Messages.json"
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.post(
            url,
            data={"From": settings.twilio_whatsapp_number, "To": to_whatsapp, "Body": body[:1550]},
            auth=(settings.twilio_account_sid, settings.twilio_auth_token),
        )
        return {"ok": resp.status_code < 300, "status_code": resp.status_code, "body": resp.text[:300]}


def get_sandbox_join_info() -> dict[str, str]:
    settings = get_settings()
    num = settings.twilio_whatsapp_number.replace("whatsapp:", "").replace("+", "").strip()
    code = settings.twilio_sandbox_join_code.strip()
    wa_link = f"https://wa.me/{num}?text={quote('join ' + code)}" if (num and code) else ""
    return {
        "number": settings.twilio_whatsapp_number,
        "join_code": code,
        "wa_me_link": wa_link,
    }


async def download_twilio_media(media_url: str) -> bytes:
    """Скачивает голосовое/медиа из Twilio (поддерживает Basic Auth и редиректы)."""
    settings = get_settings()
    auth = (
        (settings.twilio_account_sid.strip(), settings.twilio_auth_token.strip())
        if (settings.twilio_account_sid.strip() and settings.twilio_auth_token.strip())
        else None
    )
    async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
        resp = await client.get(media_url, auth=auth)
        resp.raise_for_status()
        return resp.content
