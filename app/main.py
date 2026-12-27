"""FastAPI шлюз: Web-чат, Twilio WhatsApp Sandbox, Meta Cloud API, Dashboard API."""

from __future__ import annotations

import json
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field

from config import BASE_DIR, get_settings
from db.database import get_connection, init_db, is_menu_loaded, transaction
from scripts.ingest_menu import ingest
from services.cart_service import get_cart_summary, load_or_create_session, reset_session
from services.llm_agent import process_message
from services.voice_service import transcribe_audio
from services.schedule_and_delivery import get_all_restaurants_with_branches, get_delivery_config, get_now
from services.whatsapp_meta import download_meta_media, parse_meta_incoming, send_meta_message, verify_meta_webhook
from services.whatsapp_twilio import (
    build_twiml_response,
    download_twilio_media,
    get_sandbox_join_info,
    send_twilio_message,
    split_whatsapp_message,
    validate_twilio_signature,
)


# Простой sliding-window rate limiter в памяти (защита от флуда)
_RATE_BUCKETS: dict[str, deque[float]] = defaultdict(deque)


def _check_rate_limit(key: str) -> bool:
    limit = max(5, get_settings().rate_limit_per_minute)
    now = time.monotonic()
    q = _RATE_BUCKETS[key]
    while q and now - q[0] > 60.0:
        q.popleft()
    if len(q) >= limit:
        return False
    q.append(now)
    return True


def _check_operator_pin(pin_header: str | None, pin_query: str | None) -> None:
    expected = get_settings().operator_dashboard_pin.strip()
    if not expected:
        return
    if (pin_header or "").strip() != expected and (pin_query or "").strip() != expected:
        raise HTTPException(status_code=401, detail="Invalid operator PIN")


def _get_cached_webhook_reply(message_id: str) -> str | None:
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT response_txt FROM processed_messages WHERE message_id = ?;",
            (message_id,),
        ).fetchone()
        return row["response_txt"] if row else None
    finally:
        conn.close()


def _save_cached_webhook_reply(message_id: str, channel: str, session_id: str, reply: str) -> None:
    with transaction() as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO processed_messages(message_id, channel, session_id, response_txt)
            VALUES (?, ?, ?, ?);
            """,
            (message_id, channel, session_id, reply),
        )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    if not is_menu_loaded():
        ingest()
    yield


app = FastAPI(
    title="MK Family: AI-гид по ресторанам в WhatsApp",
    version="1.0.0",
    lifespan=lifespan,
)


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=120)
    message: str = Field(min_length=1, max_length=2000)
    now_override: str | None = Field(default=None)


class ResetRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=120)


class StatusUpdateRequest(BaseModel):
    status: str = Field(pattern=r"^(sent_to_operator|confirmed_by_operator|preparing|ready|completed|cancelled)$")


@app.get("/health")
def health() -> dict[str, Any]:
    settings = get_settings()
    conn = get_connection()
    try:
        menu_cnt = conn.execute("SELECT COUNT(*) FROM menu_items;").fetchone()[0]
        rest_cnt = conn.execute("SELECT COUNT(*) FROM restaurants;").fetchone()[0]
        orders_cnt = conn.execute("SELECT COUNT(*) FROM orders;").fetchone()[0]
    finally:
        conn.close()
    return {
        "status": "ok",
        "timezone": settings.timezone,
        "now_aktobe": get_now().isoformat(),
        "restaurants": rest_cnt,
        "menu_items": menu_cnt,
        "orders": orders_cnt,
        "llm_mode": "openai_compatible" if settings.active_llm_api_key else "deterministic_fallback",
        "llm_model": settings.active_llm_model if settings.active_llm_api_key else None,
        "twilio_sandbox": get_sandbox_join_info(),
    }


@app.get("/api/config/demo")
def demo_config() -> dict[str, Any]:
    """Безопасная публичная конфигурация (без секретных ключей!)."""
    settings = get_settings()
    return {
        "timezone": settings.timezone,
        "now_aktobe": get_now().strftime("%Y-%m-%dT%H:%M"),
        "llm_active": bool(settings.active_llm_api_key),
        "llm_model": settings.active_llm_model if settings.active_llm_api_key else "deterministic_fallback",
        "twilio_sandbox": get_sandbox_join_info(),
        "disclaimer": "Прототип: используйте только тестовые номера и вымышленные адреса. Оплата только имитируется.",
    }


@app.post("/api/chat")
def api_chat(req: ChatRequest) -> dict[str, Any]:
    if not _check_rate_limit(f"web:{req.session_id}"):
        raise HTTPException(status_code=429, detail="Слишком много сообщений, подождите минуту.")
    return process_message(
        session_id=req.session_id,
        user_message=req.message,
        channel="web",
        now_override=req.now_override,
    )



@app.post("/api/voice")
async def api_voice(
    session_id: str = Form(...),
    now_override: str | None = Form(default=None),
    audio: UploadFile = File(...),
) -> dict[str, Any]:
    """Принимает голосовое сообщение из браузера, распознаёт RU/KZ и передаёт в ядро бота."""
    if not _check_rate_limit(f"web:{session_id}"):
        raise HTTPException(status_code=429, detail="Слишком много сообщений, подождите минуту.")
    audio_bytes = await audio.read()
    if len(audio_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Аудио слишком большое (>10 МБ).")
    tr = transcribe_audio(audio_bytes, audio.content_type or "audio/webm")
    if not tr.get("ok"):
        raise HTTPException(status_code=400, detail=tr.get("error", "Ошибка распознавания речи"))
    transcript = tr["transcript"]
    res = process_message(
        session_id=session_id,
        user_message=transcript,
        channel="web_voice",
        now_override=now_override or None,
    )
    res["transcript"] = transcript
    res["stt_provider"] = tr.get("provider")
    return res

@app.post("/api/session/reset")
def api_reset(req: ResetRequest) -> dict[str, Any]:
    fresh = reset_session(req.session_id)
    return {"ok": True, "session": fresh}


@app.get("/api/session/{session_id}")
def api_get_session(session_id: str) -> dict[str, Any]:
    sess = load_or_create_session(session_id)
    return {"session": sess, "cart": get_cart_summary(session_id)}


@app.post("/webhook/twilio")
async def webhook_twilio(request: Request) -> Response:
    """Официальный webhook Twilio WhatsApp Sandbox (с идемпотентностью по MessageSid)."""
    form = await request.form()
    params = {k: str(v) for k, v in form.items()}
    sig = request.headers.get("X-Twilio-Signature", "")
    if not validate_twilio_signature(str(request.url), params, sig):
        raise HTTPException(status_code=403, detail="Invalid Twilio signature")

    msg_sid = params.get("MessageSid", "")
    sender = params.get("From", "twilio:unknown")
    body = params.get("Body", "").strip()
    voice_prefix = ""

    if not body and int(params.get("NumMedia", "0") or 0) > 0:
        media_url = params.get("MediaUrl0", "")
        media_type = params.get("MediaContentType0", "audio/ogg")
        if media_url and "audio" in media_type.lower():
            try:
                audio_bytes = await download_twilio_media(media_url)
                tr = transcribe_audio(audio_bytes, media_type)
                if tr.get("ok"):
                    body = tr["transcript"]
                    voice_prefix = f"🎤 «{body}»\n\n"
            except Exception:
                body = ""

    if not body:
        return Response(content=build_twiml_response("Отправьте текст или голосовое сообщение — я помогу подобрать меню MK Family!"), media_type="application/xml")

    if msg_sid:
        cached = _get_cached_webhook_reply(msg_sid)
        if cached is not None:
            return Response(content=build_twiml_response(cached), media_type="application/xml")

    if not _check_rate_limit(sender):
        return Response(content=build_twiml_response("Подождите немного перед следующим сообщением."), media_type="application/xml")

    res = process_message(session_id=sender, user_message=body, channel="twilio")
    reply_txt = voice_prefix + res["reply"]
    if msg_sid:
        _save_cached_webhook_reply(msg_sid, "twilio", sender, reply_txt)
    for part in split_whatsapp_message(reply_txt):
        send_res = await send_twilio_message(sender, part)
        print("TWILIO_SEND:", send_res)
    return Response(content='<?xml version="1.0" encoding="UTF-8"?><Response></Response>', media_type="application/xml")


@app.get("/webhook/meta")
def webhook_meta_verify(
    hub_mode: str | None = Query(default=None, alias="hub.mode"),
    hub_verify_token: str | None = Query(default=None, alias="hub.verify_token"),
    hub_challenge: str | None = Query(default=None, alias="hub.challenge"),
) -> PlainTextResponse:
    ok, val = verify_meta_webhook(hub_mode, hub_verify_token, hub_challenge)
    if not ok:
        raise HTTPException(status_code=403, detail="Verification failed")
    return PlainTextResponse(content=val)


@app.post("/webhook/meta")
async def webhook_meta_receive(request: Request) -> dict[str, Any]:
    """Официальный webhook Meta WhatsApp Cloud API (с идемпотентностью по message_id)."""
    payload = await request.json()
    incoming = parse_meta_incoming(payload)
    processed = 0
    for item in incoming:
        mid = item["message_id"]
        if _get_cached_webhook_reply(mid) is not None:
            continue
        sender = f"meta:{item['from']}"
        if not _check_rate_limit(sender):
            continue
        text_in = item.get("text", "")
        v_prefix = ""
        if item.get("type") == "audio":
            try:
                aud_bytes, aud_mime = await download_meta_media(item["media_id"])
                tr = transcribe_audio(aud_bytes, aud_mime)
                if tr.get("ok"):
                    text_in = tr["transcript"]
                    v_prefix = f"🎤 «{text_in}»\n\n"
            except Exception:
                text_in = ""
        if not text_in:
            continue
        res = process_message(session_id=sender, user_message=text_in, channel="meta")
        full_reply = v_prefix + res["reply"]
        _save_cached_webhook_reply(mid, "meta", sender, full_reply)
        await send_meta_message(item["from"], full_reply)
        processed += 1
    return {"ok": True, "processed": processed}


@app.get("/api/orders")
def api_orders(
    x_operator_pin: str | None = Header(default=None),
    pin: str | None = Query(default=None),
) -> dict[str, Any]:
    _check_operator_pin(x_operator_pin, pin)
    conn = get_connection()
    try:
        orders = [dict(r) for r in conn.execute("SELECT * FROM orders ORDER BY created_at DESC LIMIT 100;").fetchall()]
        suborders = [dict(r) for r in conn.execute("SELECT * FROM order_suborders ORDER BY id;").fetchall()]
        items = [dict(r) for r in conn.execute("SELECT * FROM order_items ORDER BY id;").fetchall()]
        so_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
        it_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for s in suborders:
            so_map[s["order_id"]].append(s)
        for i in items:
            it_map[i["order_id"]].append(i)
        for o in orders:
            o["suborders"] = so_map.get(o["order_id"], [])
            o["items"] = it_map.get(o["order_id"], [])
        return {"orders": orders}
    finally:
        conn.close()


@app.post("/api/orders/{order_id}/status")
def api_order_status(
    order_id: str,
    req: StatusUpdateRequest,
    x_operator_pin: str | None = Header(default=None),
    pin: str | None = Query(default=None),
) -> dict[str, Any]:
    _check_operator_pin(x_operator_pin, pin)
    with transaction() as conn:
        cur = conn.execute("UPDATE orders SET status = ? WHERE order_id = ?;", (req.status, order_id))
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Order not found")
    return {"ok": True, "order_id": order_id, "status": req.status}


@app.get("/api/escalations")
def api_escalations(
    x_operator_pin: str | None = Header(default=None),
    pin: str | None = Query(default=None),
) -> dict[str, Any]:
    _check_operator_pin(x_operator_pin, pin)
    conn = get_connection()
    try:
        rows = [dict(r) for r in conn.execute("SELECT * FROM escalations ORDER BY created_at DESC LIMIT 100;").fetchall()]
        for r in rows:
            r["dish_ids"] = json.loads(r["dish_ids"])
        return {"escalations": rows}
    finally:
        conn.close()


@app.post("/api/escalations/{esc_id}/resolve")
def api_resolve_escalation(
    esc_id: int,
    x_operator_pin: str | None = Header(default=None),
    pin: str | None = Query(default=None),
) -> dict[str, Any]:
    _check_operator_pin(x_operator_pin, pin)
    with transaction() as conn:
        cur = conn.execute("UPDATE escalations SET status = 'resolved' WHERE id = ?;", (esc_id,))
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Escalation not found")
    return {"ok": True, "id": esc_id, "status": "resolved"}


@app.get("/api/unmatched")
def api_unmatched() -> dict[str, Any]:
    conn = get_connection()
    try:
        top = [
            dict(r)
            for r in conn.execute(
                """
                SELECT raw_query, requested_restaurant, reason, COUNT(*) AS cnt, MAX(created_at) AS last_seen
                FROM unmatched_queries
                GROUP BY normalized_query, requested_restaurant, reason
                ORDER BY cnt DESC, last_seen DESC
                LIMIT 50;
                """
            ).fetchall()
        ]
        recent = [
            dict(r)
            for r in conn.execute("SELECT * FROM unmatched_queries ORDER BY created_at DESC LIMIT 50;").fetchall()
        ]
        for r in recent:
            r["suggested_alternatives"] = json.loads(r["suggested_alternatives"])
        return {"top": top, "recent": recent}
    finally:
        conn.close()


@app.get("/api/analytics")
def api_analytics() -> dict[str, Any]:
    conn = get_connection()
    try:
        q_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_queries,
                AVG(latency_ms) AS avg_latency_ms,
                SUM(prompt_tokens) AS total_prompt_tokens,
                SUM(completion_tokens) AS total_completion_tokens,
                SUM(cost_usd) AS total_cost_usd,
                SUM(injection_blocked) AS injections_blocked
            FROM query_logs;
            """
        ).fetchone()
        o_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_orders,
                SUM(is_split_order) AS split_orders,
                SUM(has_allergy_flag) AS allergy_orders,
                SUM(food_total_kzt) AS gmv_food_kzt
            FROM orders;
            """
        ).fetchone()
        unmatched_cnt = conn.execute("SELECT COUNT(*) FROM unmatched_queries;").fetchone()[0]
        open_esc = conn.execute("SELECT COUNT(*) FROM escalations WHERE status = 'open';").fetchone()[0]
        rest_rows = conn.execute("SELECT restaurants_used FROM query_logs;").fetchall()
        rest_dist: dict[str, int] = defaultdict(int)
        for rr in rest_rows:
            for r_name in json.loads(rr["restaurants_used"]):
                rest_dist[r_name] += 1
        intent_rows = conn.execute(
            "SELECT intent, COUNT(*) AS cnt FROM query_logs GROUP BY intent ORDER BY cnt DESC LIMIT 12;"
        ).fetchall()
        recent_logs = [
            dict(r)
            for r in conn.execute(
                "SELECT id, session_id, channel, language, user_message, intent, latency_ms, provider_mode, injection_blocked, cost_usd, created_at FROM query_logs ORDER BY id DESC LIMIT 20;"
            ).fetchall()
        ]
        total_orders = int(o_row["total_orders"] or 0)
        total_queries = int(q_row["total_queries"] or 0)
        total_cost = float(q_row["total_cost_usd"] or 0.0)
        return {
            "total_queries": total_queries,
            "total_orders": total_orders,
            "split_orders": int(o_row["split_orders"] or 0),
            "allergy_orders": int(o_row["allergy_orders"] or 0),
            "gmv_food_kzt": int(o_row["gmv_food_kzt"] or 0),
            "conversion_pct": round((total_orders / total_queries) * 100, 1) if total_queries else 0.0,
            "avg_latency_ms": round(float(q_row["avg_latency_ms"] or 0.0), 1),
            "total_prompt_tokens": int(q_row["total_prompt_tokens"] or 0),
            "total_completion_tokens": int(q_row["total_completion_tokens"] or 0),
            "total_cost_usd": round(total_cost, 5),
            "avg_cost_per_order_usd": round(total_cost / total_orders, 5) if total_orders else 0.0,
            "injections_blocked": int(q_row["injections_blocked"] or 0),
            "unmatched_count": unmatched_cnt,
            "open_escalations": open_esc,
            "restaurant_popularity": dict(sorted(rest_dist.items(), key=lambda x: x[1], reverse=True)),
            "intents": [dict(r) for r in intent_rows],
            "recent_logs": recent_logs,
        }
    finally:
        conn.close()


@app.get("/api/menu/audit")
def api_menu_audit() -> dict[str, Any]:
    report_path = get_settings().reports_dir / "menu_audit.json"
    if report_path.exists():
        return json.loads(report_path.read_text(encoding="utf-8"))
    conn = get_connection()
    try:
        rows = [
            dict(r)
            for r in conn.execute(
                "SELECT id, restaurant, name, portion, price_kzt, data_warning FROM menu_items WHERE data_warning != '';"
            ).fetchall()
        ]
        return {"warnings_count": len(rows), "warnings": rows}
    finally:
        conn.close()


@app.get("/api/menu/stats")
def api_menu_stats() -> dict[str, Any]:
    return {
        "restaurants": get_all_restaurants_with_branches(),
        "delivery": get_delivery_config(),
    }


@app.get("/", response_class=HTMLResponse)
def web_chat_page() -> HTMLResponse:
    p = BASE_DIR / "web" / "index.html"
    if p.exists():
        return HTMLResponse(p.read_text(encoding="utf-8"))
    return HTMLResponse("<h2>Web-чат появится после установки Части 4 (install_mk_part4.py). API уже работает! Проверьте <a href='/health'>/health</a> или <a href='/docs'>/docs</a>.</h2>")


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard_page() -> HTMLResponse:
    p = BASE_DIR / "web" / "dashboard.html"
    if p.exists():
        return HTMLResponse(p.read_text(encoding="utf-8"))
    return HTMLResponse("<h2>Панель оператора появится после установки Части 4 (install_mk_part4.py). API аналитики уже доступен: <a href='/api/analytics'>/api/analytics</a></h2>")
