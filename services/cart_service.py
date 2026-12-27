"""Персистентные сессии, FSM, Split-Cart (единая корзина по нескольким ресторанам),
оформление заказа с жёсткой проверкой confirmed=True и эскалации оператору.
"""

from __future__ import annotations

import json
import secrets
from datetime import datetime
from pathlib import Path
from typing import Any

from db.database import get_connection, transaction
from services.schedule_and_delivery import (
    calculate_split_delivery,
    check_availability_and_time,
    get_delivery_config,
    get_now,
)
from services.search_engine import get_dish_by_id
from services.text_norm import detect_zone_from_text, format_kzt, validate_phone_kz


PAYMENT_LABELS = {
    "cash": "Наличные при получении (имитация)",
    "kaspi_qr_stub": "Kaspi QR (тестовая заглушка, оплата НЕ списывается)",
    "card_on_delivery": "Картой курьеру / при выдаче (имитация)",
}


def load_or_create_session(
    session_id: str,
    channel: str = "web",
    db_path: Path | None = None,
) -> dict[str, Any]:
    with transaction(db_path) as conn:
        row = conn.execute("SELECT * FROM sessions WHERE session_id = ?;", (session_id,)).fetchone()
        if not row:
            conn.execute(
                "INSERT INTO sessions(session_id, channel) VALUES (?, ?);",
                (session_id, channel),
            )
            row = conn.execute("SELECT * FROM sessions WHERE session_id = ?;", (session_id,)).fetchone()
        return {
            "session_id": row["session_id"],
            "channel": row["channel"],
            "language": row["language"],
            "fsm_state": row["fsm_state"],
            "history": json.loads(row["history_json"]),
            "preferences": json.loads(row["preferences_json"]),
            "cart": json.loads(row["cart_json"]),
            "checkout": json.loads(row["checkout_json"]),
            "upsell_offered_ids": json.loads(row["upsell_offered_ids"]),
            "upsell_declined": bool(row["upsell_declined"]),
            "last_tool_trace": json.loads(row["last_tool_trace"]),
            "now_override": row["now_override"],
        }


def save_session(session: dict[str, Any], db_path: Path | None = None) -> None:
    # Ограничиваем историю последними 24 сообщениями (компактный контекст + экономия токенов)
    trimmed_history = session.get("history", [])[-24:]
    with transaction(db_path) as conn:
        conn.execute(
            """
            UPDATE sessions SET
                channel = ?,
                language = ?,
                fsm_state = ?,
                history_json = ?,
                preferences_json = ?,
                cart_json = ?,
                checkout_json = ?,
                upsell_offered_ids = ?,
                upsell_declined = ?,
                last_tool_trace = ?,
                now_override = ?,
                updated_at = datetime('now')
            WHERE session_id = ?;
            """,
            (
                session.get("channel", "web"),
                session.get("language", "ru"),
                session.get("fsm_state", "greeting"),
                json.dumps(trimmed_history, ensure_ascii=False),
                json.dumps(session.get("preferences", {}), ensure_ascii=False),
                json.dumps(session.get("cart", []), ensure_ascii=False),
                json.dumps(session.get("checkout", {}), ensure_ascii=False),
                json.dumps(session.get("upsell_offered_ids", []), ensure_ascii=False),
                int(bool(session.get("upsell_declined", False))),
                json.dumps(session.get("last_tool_trace", []), ensure_ascii=False),
                session.get("now_override"),
                session["session_id"],
            ),
        )


def reset_session(session_id: str, db_path: Path | None = None) -> dict[str, Any]:
    with transaction(db_path) as conn:
        conn.execute("DELETE FROM sessions WHERE session_id = ?;", (session_id,))
    return load_or_create_session(session_id, db_path=db_path)


def add_to_cart(
    session_id: str,
    dish_id: str,
    quantity: int = 1,
    special_request: str = "",
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Добавляет реальное блюдо по ID (цены берутся СТРОГО из SQLite!)."""
    qty = max(1, min(50, int(quantity)))
    dish = get_dish_by_id(dish_id, db_path)
    if not dish:
        return {"ok": False, "error": f"Позиция с ID «{dish_id}» не найдена в меню."}

    session = load_or_create_session(session_id, db_path=db_path)
    cart: list[dict[str, Any]] = session["cart"]

    for item in cart:
        if item["id"] == dish["id"]:
            item["quantity"] = min(50, int(item["quantity"]) + qty)
            if special_request:
                item["special_request"] = special_request
            break
    else:
        cart.append(
            {
                "id": dish["id"],
                "restaurant": dish["restaurant"],
                "name": dish["name"],
                "portion": dish["portion"],
                "price_kzt": dish["price_kzt"],
                "dish_type": dish["dish_type"],
                "quantity": qty,
                "special_request": special_request,
                "data_warning": dish["data_warning"],
                "contains_pepper_on_side": dish["contains_pepper_on_side"],
                "allergen_mentions": dish["allergen_mentions"],
            }
        )

    session["fsm_state"] = "selecting"
    save_session(session, db_path)
    return {
        "ok": True,
        "added": {"id": dish["id"], "name": dish["name"], "restaurant": dish["restaurant"], "quantity": qty, "price_kzt": dish["price_kzt"]},
        "warnings": (
            [f"В описании [{dish['id']}] на сайте возможна неточность: {dish['data_warning']}"]
            if dish["data_warning"] else []
        ),
        "pepper_note": (
            f"Блюдо [{dish['id']}] {dish['name']} подаётся с острым перчиком — можно попросить убрать."
            if dish["contains_pepper_on_side"] else ""
        ),
        "cart": get_cart_summary(session_id, db_path),
    }


def update_cart_item(
    session_id: str,
    dish_id: str,
    quantity: int,
    db_path: Path | None = None,
) -> dict[str, Any]:
    session = load_or_create_session(session_id, db_path=db_path)
    target = dish_id.strip().upper()
    new_cart: list[dict[str, Any]] = []
    found = False
    for item in session["cart"]:
        if item["id"].upper() == target:
            found = True
            if int(quantity) > 0:
                item["quantity"] = min(50, int(quantity))
                new_cart.append(item)
        else:
            new_cart.append(item)
    session["cart"] = new_cart
    if not new_cart:
        session["fsm_state"] = "discovery"
    save_session(session, db_path)
    return {"ok": found, "cart": get_cart_summary(session_id, db_path)}


def clear_cart(session_id: str, db_path: Path | None = None) -> dict[str, Any]:
    session = load_or_create_session(session_id, db_path=db_path)
    session["cart"] = []
    session["checkout"] = {}
    session["upsell_offered_ids"] = []
    session["upsell_declined"] = False
    session["fsm_state"] = "discovery"
    save_session(session, db_path)
    return {"ok": True, "cart": get_cart_summary(session_id, db_path)}


def mark_upsell_offered(session_id: str, dish_id: str, db_path: Path | None = None) -> None:
    session = load_or_create_session(session_id, db_path=db_path)
    if dish_id not in session["upsell_offered_ids"]:
        session["upsell_offered_ids"].append(dish_id)
    session["fsm_state"] = "upsell"
    save_session(session, db_path)


def decline_upsell(session_id: str, db_path: Path | None = None) -> dict[str, Any]:
    session = load_or_create_session(session_id, db_path=db_path)
    session["upsell_declined"] = True
    save_session(session, db_path)
    return {"ok": True, "upsell_declined": True}


def get_cart_summary(session_id: str, db_path: Path | None = None) -> dict[str, Any]:
    """Возвращает корзину, сгруппированную по ресторанам (Split-Cart) с отдельным расчётом доставки."""
    session = load_or_create_session(session_id, db_path=db_path)
    cart = session["cart"]
    checkout = session["checkout"]
    prefs = session["preferences"]

    if not cart:
        return {
            "empty": True,
            "items": [],
            "is_split_order": False,
            "restaurant_count": 0,
            "food_total_kzt": 0,
            "delivery_fee_min_kzt": 0,
            "estimated_total_from_kzt": 0,
            "suborders": [],
            "has_allergy_flag": bool(prefs.get("allergies")),
            "has_data_warning": False,
            "has_pepper_on_side_flag": False,
        }

    grouped: dict[str, list[dict[str, Any]]] = {}
    subtotals: dict[str, int] = {}
    for item in cart:
        r = item["restaurant"]
        grouped.setdefault(r, []).append(
            {**item, "line_total_kzt": int(item["price_kzt"]) * int(item["quantity"])}
        )
        subtotals[r] = subtotals.get(r, 0) + int(item["price_kzt"]) * int(item["quantity"])

    fulfillment = checkout.get("fulfillment_type") or "delivery"
    zone = checkout.get("delivery_zone")
    address = checkout.get("delivery_address")
    req_time = checkout.get("requested_time_raw")

    split = calculate_split_delivery(
        subtotals_by_restaurant=subtotals,
        zone=zone,
        address=address,
        fulfillment_type=fulfillment,
        now_override=session.get("now_override"),
        requested_time=req_time,
        db_path=db_path,
    )

    # Приклеиваем позиции к каждому подзаказу
    for so in split["suborders"]:
        so["items"] = grouped[so["restaurant"]]

    has_data_warning = any(bool(i.get("data_warning")) for i in cart)
    has_pepper = any(bool(i.get("contains_pepper_on_side")) for i in cart)
    has_allergy = bool(prefs.get("allergies")) or bool(checkout.get("allergy_note"))

    return {
        "empty": False,
        "fulfillment_type": fulfillment,
        "delivery_zone": zone,
        "delivery_address": address,
        "items_count": sum(int(i["quantity"]) for i in cart),
        "is_split_order": split["is_split_order"],
        "restaurant_count": split["restaurant_count"],
        "food_total_kzt": split["food_total_kzt"],
        "delivery_fee_min_kzt": split["delivery_fee_min_kzt"],
        "estimated_total_from_kzt": split["estimated_total_from_kzt"],
        "needs_zone_clarification": split["needs_zone_clarification"],
        "suborders": split["suborders"],
        "has_allergy_flag": has_allergy,
        "has_data_warning": has_data_warning,
        "has_pepper_on_side_flag": has_pepper,
        "needs_operator_verify": (has_allergy or has_data_warning),
        "final_price_note": split["final_price_note"],
    }


def set_checkout_details(
    session_id: str,
    fulfillment_type: str | None = None,
    delivery_zone: str | None = None,
    delivery_address: str | None = None,
    pickup_branch: str | None = None,
    requested_time: str | None = None,
    payment_method: str | None = None,
    customer_name: str | None = None,
    customer_phone: str | None = None,
    operator_notes: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Сохраняет и валидирует шаги оформления заказа."""
    session = load_or_create_session(session_id, db_path=db_path)
    ch = session["checkout"]
    cfg = get_delivery_config(db_path)
    errors: list[str] = []

    if fulfillment_type:
        ft = fulfillment_type.strip().lower()
        if ft in ("delivery", "доставка"):
            ch["fulfillment_type"] = "delivery"
        elif ft in ("pickup", "самовывоз"):
            ch["fulfillment_type"] = "pickup"
            ch["delivery_zone"] = None
            ch["delivery_address"] = None
        else:
            errors.append("Способ получения должен быть «delivery» (доставка) или «pickup» (самовывоз).")

    if delivery_address:
        ch["delivery_address"] = delivery_address.strip()
        z, _ = detect_zone_from_text(delivery_address, cfg["suburb_keywords"])
        if z and not delivery_zone:
            ch["delivery_zone"] = z

    if delivery_zone:
        dz = delivery_zone.strip().lower()
        if dz in ("city", "город"):
            ch["delivery_zone"] = "city"
        elif dz in ("suburb", "пригород", "за городом"):
            ch["delivery_zone"] = "suburb"
        else:
            errors.append("Зона должна быть «city» (город) или «suburb» (пригород).")

    if pickup_branch:
        ch["pickup_branch"] = pickup_branch.strip()

    if requested_time:
        rests = sorted({i["restaurant"] for i in session["cart"]})
        ft_curr = ch.get("fulfillment_type") or "delivery"
        if not rests:
            errors.append("Сначала добавьте блюда в корзину.")
        else:
            # Проверяем время по КАЖДОМУ ресторану в split-корзине!
            time_checks = [
                check_availability_and_time(
                    restaurant=r,
                    fulfillment_type=ft_curr,
                    requested_time=requested_time,
                    now_override=session.get("now_override"),
                    db_path=db_path,
                )
                for r in rests
            ]
            bad = [tc for tc in time_checks if not tc["allowed"]]
            if bad:
                for tc in bad:
                    errors.append(
                        f"{tc['restaurant']}: {tc['reason']} Ближайшее доступное время: {tc['earliest_valid_label']}."
                    )
            else:
                ch["requested_time_raw"] = requested_time
                ch["requested_time_iso"] = time_checks[0]["requested_time_iso"]
                ch["requested_time_label"] = time_checks[0]["requested_time_label"]

    if payment_method:
        pm = payment_method.strip().lower()
        pm_map = {
            "cash": "cash",
            "наличные": "cash",
            "kaspi": "kaspi_qr_stub",
            "kaspi_qr_stub": "kaspi_qr_stub",
            "каспи": "kaspi_qr_stub",
            "card": "card_on_delivery",
            "card_on_delivery": "card_on_delivery",
            "карта": "card_on_delivery",
            "картой": "card_on_delivery",
        }
        if pm in pm_map:
            ch["payment_method"] = pm_map[pm]
        else:
            errors.append("Способ оплаты: наличные, Kaspi QR (заглушка) или картой при получении.")

    if customer_name:
        ch["customer_name"] = customer_name.strip()[:80]

    if customer_phone:
        ok, norm_phone = validate_phone_kz(customer_phone)
        if not ok:
            errors.append("Неверный формат телефона. Используйте тестовый номер формата +7 700 000 00 00.")
        else:
            ch["customer_phone"] = norm_phone

    if operator_notes is not None:
        ch["operator_notes"] = operator_notes.strip()[:500]

    save_session(session, db_path)
    preview = get_order_preview(session_id, db_path)
    return {"ok": len(errors) == 0, "errors": errors, "preview": preview}


def get_order_preview(session_id: str, db_path: Path | None = None) -> dict[str, Any]:
    session = load_or_create_session(session_id, db_path=db_path)
    cart_summary = get_cart_summary(session_id, db_path)
    ch = session["checkout"]
    missing: list[str] = []

    if cart_summary["empty"]:
        missing.append("cart")
    ft = ch.get("fulfillment_type")
    if not ft:
        missing.append("fulfillment_type")
    if ft == "delivery":
        if not ch.get("delivery_zone"):
            missing.append("delivery_zone")
        if not ch.get("delivery_address"):
            missing.append("delivery_address")
    if not ch.get("requested_time_iso"):
        missing.append("requested_time")
    if not ch.get("payment_method"):
        missing.append("payment_method")
    if not ch.get("customer_name"):
        missing.append("customer_name")
    if not ch.get("customer_phone"):
        missing.append("customer_phone")

    ready = len(missing) == 0
    return {
        "ready_to_confirm": ready,
        "missing_fields": missing,
        "cart": cart_summary,
        "checkout": {
            **ch,
            "payment_label": PAYMENT_LABELS.get(ch.get("payment_method", ""), ""),
        },
        "test_data_notice": "Прототип: используйте только тестовые номера и вымышленные адреса. Оплата только имитируется.",
    }


def escalate_to_operator(
    session_id: str,
    reason: str,
    summary: str,
    dish_ids: list[str] | None = None,
    channel: str = "web",
    db_path: Path | None = None,
) -> dict[str, Any]:
    with transaction(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO escalations(session_id, channel, reason, summary, dish_ids)
            VALUES (?, ?, ?, ?, ?);
            """,
            (
                session_id,
                channel,
                reason,
                summary[:1000],
                json.dumps(dish_ids or [], ensure_ascii=False),
            ),
        )
        esc_id = cur.lastrowid
    return {
        "ok": True,
        "escalation_id": esc_id,
        "message": "Вопрос зафиксирован и передан оператору MK Family (демо-панель /dashboard).",
    }


def create_order(
    session_id: str,
    confirmed: bool = False,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Создаёт заказ с жёстким гейтом confirmed=True и повторной проверкой всех правил."""
    if confirmed is not True:
        return {
            "ok": False,
            "error": "Требуется явное подтверждение гостя (confirmed=true) после показа полной сводки заказа.",
        }

    preview = get_order_preview(session_id, db_path)
    if not preview["ready_to_confirm"]:
        return {
            "ok": False,
            "error": f"Не хватает данных для оформления: {', '.join(preview['missing_fields'])}.",
            "missing_fields": preview["missing_fields"],
        }

    session = load_or_create_session(session_id, db_path=db_path)
    ch = session["checkout"]
    cart = preview["cart"]
    now_dt = get_now(session.get("now_override"))

    # Повторная жёсткая проверка часов/60 минут прямо перед записью заказа
    for so in cart["suborders"]:
        avail = check_availability_and_time(
            restaurant=so["restaurant"],
            fulfillment_type=ch["fulfillment_type"],
            requested_time=ch["requested_time_iso"],
            now_override=session.get("now_override"),
            db_path=db_path,
        )
        if not avail["allowed"]:
            return {
                "ok": False,
                "error": f"Время больше недоступно для {so['restaurant']}: {avail['reason']} Ближайшее: {avail['earliest_valid_label']}.",
            }

    order_id = f"MKF-{now_dt.strftime('%Y%m%d')}-{secrets.token_hex(2).upper()}"
    allergies = session["preferences"].get("allergies", [])
    notes_parts = []
    if ch.get("operator_notes"):
        notes_parts.append(ch["operator_notes"])
    if allergies:
        notes_parts.append(f"АЛЛЕРГИЯ: {', '.join(allergies)} (проверить состав соусов/специй на кухне!)")
    if cart["has_data_warning"]:
        notes_parts.append("Есть позиции с расхождением названия и описания на сайте — сверить с кухней.")
    if cart["has_pepper_on_side_flag"]:
        notes_parts.append("В заказе есть блюдо с острым перчиком в подаче — уточнить «нужен ли перчик».")
    operator_notes = " | ".join(notes_parts)

    with transaction(db_path) as conn:
        conn.execute(
            """
            INSERT INTO orders(
                order_id, session_id, channel, customer_name, customer_phone,
                fulfillment_type, delivery_zone, delivery_address,
                requested_time_iso, requested_time_label,
                payment_method, payment_status,
                food_total_kzt, delivery_fee_min_kzt, estimated_total_from_kzt,
                is_split_order, restaurant_count,
                has_allergy_flag, has_data_warning, has_pepper_on_side_flag,
                needs_operator_verify, operator_notes, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                order_id,
                session_id,
                session["channel"],
                ch["customer_name"],
                ch["customer_phone"],
                ch["fulfillment_type"],
                ch.get("delivery_zone"),
                ch.get("delivery_address"),
                ch["requested_time_iso"],
                ch["requested_time_label"],
                ch["payment_method"],
                "simulated_pending",
                cart["food_total_kzt"],
                cart["delivery_fee_min_kzt"],
                cart["estimated_total_from_kzt"],
                int(cart["is_split_order"]),
                cart["restaurant_count"],
                int(cart["has_allergy_flag"]),
                int(cart["has_data_warning"]),
                int(cart["has_pepper_on_side_flag"]),
                int(cart["needs_operator_verify"]),
                operator_notes,
                "sent_to_operator",
            ),
        )

        for so in cart["suborders"]:
            d = so["delivery"]
            open_addrs = so["availability"].get("open_branches_at_target", [])
            branch_addr = ch.get("pickup_branch") if (ch.get("pickup_branch") in open_addrs) else (open_addrs[0] if open_addrs else "")
            conn.execute(
                """
                INSERT INTO order_suborders(
                    order_id, restaurant, branch_address, subtotal_kzt,
                    free_threshold_kzt, is_free_delivery, delivery_fee_min_kzt,
                    missing_for_free_kzt, suborder_note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    order_id,
                    so["restaurant"],
                    branch_addr,
                    d["subtotal_kzt"],
                    d["free_threshold_kzt"],
                    int(d["is_free_delivery"]),
                    d["delivery_fee_min_kzt"],
                    d["missing_for_free_kzt"],
                    "Самовывоз" if ch["fulfillment_type"] == "pickup" else d["delivery_fee_label"],
                ),
            )
            for item in so["items"]:
                conn.execute(
                    """
                    INSERT INTO order_items(
                        order_id, restaurant, dish_id, dish_name, portion,
                        quantity, unit_price_kzt, line_total_kzt,
                        special_request, data_warning, pepper_on_side
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        order_id,
                        so["restaurant"],
                        item["id"],
                        item["name"],
                        item.get("portion", ""),
                        int(item["quantity"]),
                        int(item["price_kzt"]),
                        int(item["line_total_kzt"]),
                        item.get("special_request", ""),
                        item.get("data_warning", ""),
                        int(bool(item.get("contains_pepper_on_side"))),
                    ),
                )

    if cart["needs_operator_verify"]:
        reason = "allergy" if cart["has_allergy_flag"] else "data_mismatch"
        dish_ids = [i["id"] for i in session["cart"] if i.get("data_warning") or cart["has_allergy_flag"]]
        escalate_to_operator(
            session_id=session_id,
            reason=reason,
            summary=f"Заказ {order_id}: {operator_notes}",
            dish_ids=dish_ids,
            channel=session["channel"],
            db_path=db_path,
        )

    # Сбрасываем корзину после успешного заказа (для чистого следующего заказа)
    session["cart"] = []
    session["checkout"] = {}
    session["upsell_offered_ids"] = []
    session["upsell_declined"] = False
    session["fsm_state"] = "confirmed"
    save_session(session, db_path)

    return {
        "ok": True,
        "order_id": order_id,
        "status": "sent_to_operator",
        "is_split_order": cart["is_split_order"],
        "food_total_kzt": cart["food_total_kzt"],
        "delivery_fee_min_kzt": cart["delivery_fee_min_kzt"],
        "estimated_total_from_kzt": cart["estimated_total_from_kzt"],
        "payment_status": "simulated_pending",
        "needs_operator_verify": cart["needs_operator_verify"],
        "operator_notes": operator_notes,
        "final_price_note": cart["final_price_note"],
    }
