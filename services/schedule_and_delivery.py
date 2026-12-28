"""Точная логика часов работы (включая 24:00, 01:00, 02:00), 2 филиалов Traveler's Coffee,
окна доставки 10:00–24:00, min_minutes=60 и зон бесплатной доставки 7 000 / 15 000 ₸.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from config import get_settings
from db.database import get_connection
from services.text_norm import detect_zone_from_text, format_kzt, norm_text


def _resolve_tz(name: str):
    cand = (name or 'Asia/Aqtobe').strip()
    if cand == 'Asia/Aktobe':
        cand = 'Asia/Aqtobe'
    try:
        return ZoneInfo(cand)
    except Exception:
        return timezone(timedelta(hours=5))

TZ = _resolve_tz(get_settings().timezone)


def _hhmm_to_minutes(hhmm: str, is_close: bool = False) -> int:
    """Переводит 'HH:MM' в минуты от начала суток.
    '24:00' -> 1440; для времени закрытия '01:00'/'02:00' -> 1500/1560 (следующие сутки).
    """
    parts = hhmm.strip().split(":")
    h, m = int(parts[0]), int(parts[1])
    total = h * 60 + m
    if is_close:
        if hhmm.strip() == "24:00":
            return 1440
        if total < 6 * 60:  # 01:00, 02:00 — уже следующий день
            return 1440 + total
    return total


def is_clock_open(opens: str, closes: str, dt: datetime) -> bool:
    """Проверяет, открыта ли точка в момент dt (в локальной TZ Asia/Aqtobe)."""
    local_dt = dt.astimezone(TZ)
    m = local_dt.hour * 60 + local_dt.minute
    open_m = _hhmm_to_minutes(opens, is_close=False)
    close_m = _hhmm_to_minutes(closes, is_close=True)

    if close_m <= 1440:
        return open_m <= m < close_m
    # Переход через полночь (например 09:00–02:00 -> open_m=540, close_m=1560)
    after_midnight_limit = close_m - 1440
    return (m >= open_m) or (m < after_midnight_limit)


def next_open_datetime(opens: str, closes: str, ref_dt: datetime) -> datetime:
    """Возвращает ближайший момент (datetime), когда точка открыта и >= ref_dt."""
    local_dt = ref_dt.astimezone(TZ).replace(second=0, microsecond=0)
    if is_clock_open(opens, closes, local_dt):
        return local_dt
    h, m = [int(x) for x in opens.split(":")]
    candidate_today = local_dt.replace(hour=h, minute=m)
    if candidate_today >= local_dt:
        return candidate_today
    return candidate_today + timedelta(days=1)


def get_delivery_config(db_path: Path | None = None) -> dict[str, Any]:
    conn = get_connection(db_path)
    try:
        row = conn.execute("SELECT * FROM delivery_config WHERE id = 1;").fetchone()
        if not row:
            raise RuntimeError("delivery_config пуста — сначала запусти scripts/ingest_menu.py")
        return {
            "hours_text": row["hours_text"],
            "opens": row["opens"],
            "closes": row["closes"],
            "courier_from_kzt": int(row["courier_from_kzt"]),
            "free_from_city_kzt": int(row["free_from_city_kzt"]),
            "free_from_suburb_kzt": int(row["free_from_suburb_kzt"]),
            "suburb_keywords": json.loads(row["suburb_keywords_json"]),
            "min_minutes": int(row["min_minutes"]),
            "pickup_enabled": bool(row["pickup_enabled"]),
            "final_price_note": row["final_price_note"],
        }
    finally:
        conn.close()


def get_restaurant_branches(restaurant: str, db_path: Path | None = None) -> list[dict[str, Any]]:
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT r.name, r.cuisine, r.hours_source, b.address, b.opens, b.closes
            FROM restaurants r
            JOIN branches b ON b.restaurant_name = r.name
            WHERE r.name = ?
            ORDER BY b.id;
            """,
            (restaurant,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_all_restaurants_with_branches(db_path: Path | None = None) -> list[dict[str, Any]]:
    conn = get_connection(db_path)
    try:
        rests = conn.execute("SELECT * FROM restaurants ORDER BY name;").fetchall()
        branches = conn.execute("SELECT * FROM branches ORDER BY id;").fetchall()
        b_map: dict[str, list[dict[str, Any]]] = {}
        for b in branches:
            b_map.setdefault(b["restaurant_name"], []).append(
                {"address": b["address"], "opens": b["opens"], "closes": b["closes"]}
            )
        return [
            {
                "name": r["name"],
                "cuisine": r["cuisine"],
                "hours_source": r["hours_source"],
                "positions": int(r["positions"]),
                "source_url": r["source_url"],
                "branches": b_map.get(r["name"], []),
            }
            for r in rests
        ]
    finally:
        conn.close()


def get_now(now_override: str | None = None) -> datetime:
    """Возвращает текущее время в Asia/Aqtobe или переопределённое время для тестов."""
    if not now_override:
        return datetime.now(TZ).replace(second=0, microsecond=0)
    raw = now_override.strip()
    if re.fullmatch(r"\d{1,2}:\d{2}", raw):
        h, m = [int(x) for x in raw.split(":")]
        base = datetime.now(TZ)
        return base.replace(hour=h, minute=m, second=0, microsecond=0)
    raw_norm = raw.replace("Z", "+00:00").replace(" ", "T")
    dt = datetime.fromisoformat(raw_norm)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=TZ, second=0, microsecond=0)
    return dt.astimezone(TZ).replace(second=0, microsecond=0)


def parse_requested_time(
    requested_text: str | None,
    now_dt: datetime,
    min_minutes: int = 60,
) -> tuple[datetime | None, str]:
    """Парсит желаемое время заказа: 'сейчас', 'через 10 минут', 'к 19:00', 'завтра в 12:00', ISO."""
    if not requested_text or not requested_text.strip():
        return None, "missing"

    raw = requested_text.strip()
    n = norm_text(raw)

    if any(k in n for k in ("сеичас", "сейчас", "как можно скорее", "ближаиш", "ближайш", "казир", "asap", "побыстрее")):
        return now_dt + timedelta(minutes=min_minutes), "asap"

    # ISO-строка
    if re.match(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}", raw):
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00").replace(" ", "T"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=TZ)
        return dt.astimezone(TZ).replace(second=0, microsecond=0), "exact"

    # "через X минут / часов"
    m_min = re.search(r"через\s*(\d+)\s*(?:мин|минут)", n)
    if m_min:
        return now_dt + timedelta(minutes=int(m_min.group(1))), "relative"
    m_hr = re.search(r"через\s*(\d+)\s*(?:час|часа|часов|ч\b)", n)
    if m_hr:
        return now_dt + timedelta(hours=int(m_hr.group(1))), "relative"
    if "полчаса" in n:
        return now_dt + timedelta(minutes=30), "relative"

    # Время HH:MM (с учётом "завтра" / "ертен")
    m_t = re.search(r"\b(\d{1,2})\s*[:.]\s*(\d{2})\b", raw)
    if m_t:
        h, minute = int(m_t.group(1)), int(m_t.group(2))
        if h == 24 and minute == 0:
            candidate = (now_dt + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
            return candidate, "exact"
        if 0 <= h <= 23 and 0 <= minute <= 59:
            candidate = now_dt.replace(hour=h, minute=minute, second=0, microsecond=0)
            if any(k in n for k in ("завтра", "ертен")):
                candidate += timedelta(days=1)
            elif candidate < now_dt:
                # Если время уже прошло сегодня (например в 23:30 просят к 03:00 или в 18:50 к 08:30)
                candidate += timedelta(days=1)
            return candidate, "exact"

    # Просто час: "к 19", "в 20"
    m_h = re.search(r"\b(?:к|в)\s*(\d{1,2})\b", n)
    if m_h:
        h = int(m_h.group(1))
        if 0 <= h <= 23:
            candidate = now_dt.replace(hour=h, minute=0, second=0, microsecond=0)
            if any(k in n for k in ("завтра", "ертен")):
                candidate += timedelta(days=1)
            elif candidate < now_dt:
                candidate += timedelta(days=1)
            return candidate, "exact"

    return None, "unparsed"


def format_time_label(dt: datetime, now_dt: datetime) -> str:
    local_dt = dt.astimezone(TZ)
    local_now = now_dt.astimezone(TZ)
    hm = local_dt.strftime("%H:%M")
    if local_dt.date() == local_now.date():
        return f"сегодня в {hm}"
    if local_dt.date() == (local_now + timedelta(days=1)).date():
        return f"завтра в {hm}"
    return local_dt.strftime("%d.%m.%Y в %H:%M")


def _compute_earliest_valid_time(
    branches: list[dict[str, Any]],
    fulfillment_type: str,
    now_dt: datetime,
    cfg: dict[str, Any],
) -> tuple[datetime, list[str]]:
    """Находит ближайшее реальное время >= now + min_minutes, когда открыт хотя бы 1 филиал (и доставка, если нужна)."""
    base = now_dt + timedelta(minutes=cfg["min_minutes"])
    # Ищем с шагом 1 минута не более чем на 48 часов (мгновенно)
    probe = base.replace(second=0, microsecond=0)
    for _ in range(48 * 60):
        delivery_ok = True
        if fulfillment_type == "delivery":
            delivery_ok = is_clock_open(cfg["opens"], cfg["closes"], probe)
        if delivery_ok:
            open_addrs = [b["address"] for b in branches if is_clock_open(b["opens"], b["closes"], probe)]
            if open_addrs:
                return probe, open_addrs
        probe += timedelta(minutes=1)
    return base, []


def check_availability_and_time(
    restaurant: str,
    fulfillment_type: str = "delivery",
    requested_time: str | None = None,
    now_override: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Полная проверка: часы всех филиалов, окно доставки 10:00–24:00 и min_minutes=60."""
    cfg = get_delivery_config(db_path)
    branches = get_restaurant_branches(restaurant, db_path)
    if not branches:
        return {"allowed": False, "reason": f"Ресторан «{restaurant}» не найден в базе."}

    fulfillment = "pickup" if fulfillment_type == "pickup" else "delivery"
    now_dt = get_now(now_override)
    min_allowed_dt = now_dt + timedelta(minutes=cfg["min_minutes"])

    parsed_dt, parse_mode = parse_requested_time(requested_time, now_dt, cfg["min_minutes"])
    if requested_time and parse_mode == "unparsed":
        earliest_dt, earliest_addrs = _compute_earliest_valid_time(branches, fulfillment, now_dt, cfg)
        return {
            "allowed": False,
            "restaurant": restaurant,
            "fulfillment_type": fulfillment,
            "now_iso": now_dt.isoformat(),
            "reason": f"Не удалось распознать время «{requested_time}». Укажите время в формате ЧЧ:ММ (например, 19:50) или «как можно скорее».",
            "earliest_valid_iso": earliest_dt.isoformat(),
            "earliest_valid_label": format_time_label(earliest_dt, now_dt),
            "earliest_open_branches": earliest_addrs,
        }

    # Если время не задано — проверяем "прямо сейчас + 60 мин" для возможности заказа,
    # а текущие часы открытых филиалов показываем на now_dt
    target_dt = parsed_dt or min_allowed_dt

    # Статус филиалов прямо сейчас и к целевому времени
    branches_status_now = [
        {
            "address": b["address"],
            "hours": f"{b['opens']}–{b['closes']}",
            "open_now": is_clock_open(b["opens"], b["closes"], now_dt),
            "open_at_target": is_clock_open(b["opens"], b["closes"], target_dt),
        }
        for b in branches
    ]
    open_now_branches = [b for b in branches_status_now if b["open_now"]]
    open_target_branches = [b for b in branches_status_now if b["open_at_target"]]
    closed_target_branches = [b for b in branches_status_now if not b["open_at_target"]]

    delivery_open_now = is_clock_open(cfg["opens"], cfg["closes"], now_dt)
    delivery_open_target = is_clock_open(cfg["opens"], cfg["closes"], target_dt)
    earliest_dt, earliest_addrs = _compute_earliest_valid_time(branches, fulfillment, now_dt, cfg)
    earliest_pickup_dt, earliest_pickup_addrs = _compute_earliest_valid_time(branches, "pickup", now_dt, cfg)

    reasons: list[str] = []
    violation_code: str | None = None

    # 1. Правило min_minutes = 60
    if parsed_dt is not None and parsed_dt < min_allowed_dt:
        diff_min = int(round((parsed_dt - now_dt).total_seconds() / 60))
        violation_code = "too_soon"
        reasons.append(
            f"На приготовление и {'доставку' if fulfillment == 'delivery' else 'выдачу'} нужно минимум "
            f"{cfg['min_minutes']} минут (сейчас {now_dt.strftime('%H:%M')}, запрошено "
            f"{format_time_label(parsed_dt, now_dt)}, это всего через {max(0, diff_min)} мин)."
        )

    # 2. Окно доставки 10:00–24:00
    if fulfillment == "delivery" and not delivery_open_target:
        violation_code = violation_code or "delivery_closed"
        reasons.append(
            f"Доставка работает ежедневно {cfg['hours_text']}. В {format_time_label(target_dt, now_dt)} доставка недоступна."
        )

    # 3. Часы работы филиалов ресторана
    if not open_target_branches:
        violation_code = violation_code or "restaurant_closed"
        hours_desc = ", ".join(f"{b['address']} ({b['opens']}–{b['closes']})" for b in branches)
        reasons.append(
            f"Ресторан «{restaurant}» закрыт в {format_time_label(target_dt, now_dt)}. Часы работы: {hours_desc}."
        )

    allowed = len(reasons) == 0
    alt_pickup_possible = (
        (fulfillment == "delivery")
        and (not delivery_open_target)
        and bool(open_now_branches or is_clock_open(branches[0]["opens"], branches[0]["closes"], earliest_pickup_dt))
    )

    return {
        "allowed": allowed,
        "violation_code": violation_code,
        "restaurant": restaurant,
        "fulfillment_type": fulfillment,
        "now_iso": now_dt.isoformat(),
        "now_hhmm": now_dt.strftime("%H:%M"),
        "requested_time_iso": target_dt.isoformat(),
        "requested_time_label": format_time_label(target_dt, now_dt),
        "min_minutes": cfg["min_minutes"],
        "delivery_hours": cfg["hours_text"],
        "delivery_open_now": delivery_open_now,
        "delivery_open_at_target": delivery_open_target,
        "branches": branches_status_now,
        "open_branches_now": [b["address"] for b in open_now_branches],
        "open_branches_at_target": [b["address"] for b in open_target_branches],
        "closed_branches_at_target": [b["address"] for b in closed_target_branches],
        "earliest_valid_iso": earliest_dt.isoformat(),
        "earliest_valid_label": format_time_label(earliest_dt, now_dt),
        "earliest_open_branches": earliest_addrs,
        "alternative_pickup_available": alt_pickup_possible,
        "earliest_pickup_label": format_time_label(earliest_pickup_dt, now_dt),
        "earliest_pickup_branches": earliest_pickup_addrs,
        "reason": " ".join(reasons) if reasons else f"Доступно ({format_time_label(target_dt, now_dt)}).",
    }


def calculate_delivery_for_subtotal(
    subtotal_kzt: int,
    zone: str | None = None,
    address: str | None = None,
    fulfillment_type: str = "delivery",
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Считает доставку и остаток до бесплатной доставки для ОДНОГО ресторана."""
    cfg = get_delivery_config(db_path)
    subtotal = max(0, int(subtotal_kzt))

    if fulfillment_type == "pickup":
        return {
            "fulfillment_type": "pickup",
            "zone": None,
            "subtotal_kzt": subtotal,
            "free_threshold_kzt": None,
            "is_free_delivery": True,
            "delivery_fee_min_kzt": 0,
            "delivery_fee_label": "0 ₸ (самовывоз)",
            "missing_for_free_kzt": 0,
            "estimated_total_from_kzt": subtotal,
            "needs_zone_clarification": False,
            "final_price_note": cfg["final_price_note"],
        }

    resolved_zone = zone if zone in ("city", "suburb") else None
    matched_suburb: str | None = None
    if not resolved_zone and address:
        resolved_zone, matched_suburb = detect_zone_from_text(address, cfg["suburb_keywords"])

    if not resolved_zone:
        return {
            "fulfillment_type": "delivery",
            "zone": None,
            "subtotal_kzt": subtotal,
            "free_threshold_kzt": None,
            "is_free_delivery": False,
            "delivery_fee_min_kzt": cfg["courier_from_kzt"],
            "delivery_fee_label": f"от {format_kzt(cfg['courier_from_kzt'])} (уточните зону: город или пригород)",
            "missing_for_free_city_kzt": max(0, cfg["free_from_city_kzt"] - subtotal),
            "missing_for_free_suburb_kzt": max(0, cfg["free_from_suburb_kzt"] - subtotal),
            "free_from_city_kzt": cfg["free_from_city_kzt"],
            "free_from_suburb_kzt": cfg["free_from_suburb_kzt"],
            "missing_for_free_kzt": max(0, cfg["free_from_city_kzt"] - subtotal),
            "estimated_total_from_kzt": subtotal + cfg["courier_from_kzt"],
            "needs_zone_clarification": True,
            "suburb_list": cfg["suburb_keywords"],
            "final_price_note": cfg["final_price_note"],
        }

    threshold = cfg["free_from_suburb_kzt"] if resolved_zone == "suburb" else cfg["free_from_city_kzt"]
    is_free = subtotal >= threshold
    fee = 0 if is_free else cfg["courier_from_kzt"]
    missing = 0 if is_free else (threshold - subtotal)
    zone_label = "за городом / пригород" if resolved_zone == "suburb" else "по городу"

    return {
        "fulfillment_type": "delivery",
        "zone": resolved_zone,
        "zone_label": zone_label,
        "matched_suburb": matched_suburb,
        "subtotal_kzt": subtotal,
        "free_threshold_kzt": threshold,
        "is_free_delivery": is_free,
        "delivery_fee_min_kzt": fee,
        "delivery_fee_label": "бесплатно (0 ₸)" if is_free else f"от {format_kzt(fee)}",
        "missing_for_free_kzt": missing,
        "estimated_total_from_kzt": subtotal + fee,
        "needs_zone_clarification": False,
        "final_price_note": cfg["final_price_note"],
    }


def calculate_split_delivery(
    subtotals_by_restaurant: dict[str, int],
    zone: str | None = None,
    address: str | None = None,
    fulfillment_type: str = "delivery",
    now_override: str | None = None,
    requested_time: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Бонус №1: отдельный расчёт порога доставки и часов работы для КАЖДОГО ресторана."""
    suborders: list[dict[str, Any]] = []
    food_total = 0
    fee_total = 0
    needs_zone = False

    for rest_name, subtotal in subtotals_by_restaurant.items():
        d_info = calculate_delivery_for_subtotal(
            subtotal_kzt=subtotal,
            zone=zone,
            address=address,
            fulfillment_type=fulfillment_type,
            db_path=db_path,
        )
        avail = check_availability_and_time(
            restaurant=rest_name,
            fulfillment_type=fulfillment_type,
            requested_time=requested_time,
            now_override=now_override,
            db_path=db_path,
        )
        needs_zone = needs_zone or d_info["needs_zone_clarification"]
        food_total += subtotal
        fee_total += d_info["delivery_fee_min_kzt"]
        suborders.append(
            {
                "restaurant": rest_name,
                "delivery": d_info,
                "availability": avail,
            }
        )

    return {
        "is_split_order": len(subtotals_by_restaurant) > 1,
        "restaurant_count": len(subtotals_by_restaurant),
        "food_total_kzt": food_total,
        "delivery_fee_min_kzt": fee_total,
        "estimated_total_from_kzt": food_total + fee_total,
        "needs_zone_clarification": needs_zone,
        "suborders": suborders,
        "final_price_note": get_delivery_config(db_path)["final_price_note"],
    }
