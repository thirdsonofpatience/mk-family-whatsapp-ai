"""Официальный адаптер Meta WhatsApp Cloud API (verification + webhook + send)."""

from __future__ import annotations

from typing import Any

import httpx

from config import get_settings


def verify_meta_webhook(mode: str | None, token: str | None, challenge: str | None) -> tuple[bool, str]:
    settings = get_settings()
    if mode == "subscribe" and token == settings.meta_verify_token and challenge is not None:
        return True, challenge
    return False, "forbidden"


def parse_meta_incoming(payload: dict[str, Any]) -> list[dict[str, str]]:
    """Извлекает текстовые сообщения (и нажатия кнопок) из официального Meta webhook payload."""
    messages: list[dict[str, str]] = []
    for entry in payload.get("entry", []):
        for change in entry.get("changes", []):
            value = change.get("value", {})
            for msg in value.get("messages", []):
                msg_id = str(msg.get("id", ""))
                sender = str(msg.get("from", ""))
                m_type = msg.get("type", "")
                text = ""
                if m_type == "text":
                    text = msg.get("text", {}).get("body", "")
                elif m_type == "interactive":
                    inter = msg.get("interactive", {})
                    if "button_reply" in inter:
                        text = inter["button_reply"].get("title", "")
                    elif "list_reply" in inter:
                        text = inter["list_reply"].get("title", "")
                elif m_type == "audio":
                    aud = msg.get("audio", {})
                    if msg_id and sender and aud.get("id"):
                        messages.append({
                            "message_id": msg_id,
                            "from": sender,
                            "type": "audio",
                            "media_id": str(aud["id"]),
                            "mime_type": str(aud.get("mime_type", "audio/ogg")),
                        })
                    continue
                if msg_id and sender and text.strip():
                    messages.append({"message_id": msg_id, "from": sender, "type": "text", "text": text.strip()})
    return messages


async def send_meta_message(to_wa_id: str, body: str) -> dict[str, Any]:
    """Отправляет сообщение через официальный Graph API Meta WhatsApp Cloud."""
    settings = get_settings()
    if not (settings.meta_access_token and settings.meta_phone_number_id):
        return {"ok": False, "error": "META_ACCESS_TOKEN / META_PHONE_NUMBER_ID не заданы."}
    url = (
        f"https://graph.facebook.com/{settings.meta_graph_api_version}/"
        f"{settings.meta_phone_number_id}/messages"
    )
    headers = {
        "Authorization": f"Bearer {settings.meta_access_token}",
        "Content-Type": "application/json",
    }
    json_body = {
        "messaging_product": "whatsapp",
        "to": to_wa_id,
        "type": "text",
        "text": {"body": body[:4000]},
    }
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.post(url, headers=headers, json=json_body)
        return {"ok": resp.status_code < 300, "status_code": resp.status_code, "body": resp.text[:300]}


async def download_meta_media(media_id: str) -> tuple[bytes, str]:
    """Скачивает голосовое сообщение из Meta Graph API по media_id."""
    settings = get_settings()
    headers = {"Authorization": f"Bearer {settings.meta_access_token}"}
    meta_url = f"https://graph.facebook.com/{settings.meta_graph_api_version}/{media_id}"
    async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
        info = await client.get(meta_url, headers=headers)
        info.raise_for_status()
        j = info.json()
        dl_url = j["url"]
        mime = j.get("mime_type", "audio/ogg")
        media_resp = await client.get(dl_url, headers=headers)
        media_resp.raise_for_status()
        return media_resp.content, mime
