"""JSON-схемы тулов (OpenAI-compatible tool-calling) и детерминированный диспетчер."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from services.budget_optimizer import build_budget_set
from services.cart_service import (
    add_to_cart,
    clear_cart,
    create_order,
    decline_upsell,
    escalate_to_operator,
    get_cart_summary,
    get_order_preview,
    load_or_create_session,
    mark_upsell_offered,
    set_checkout_details,
    update_cart_item,
)
from services.schedule_and_delivery import (
    calculate_delivery_for_subtotal,
    calculate_split_delivery,
    check_availability_and_time,
)
from services.search_engine import (
    check_dish_safety,
    hybrid_search,
    log_unmatched_query,
    recommend_restaurants,
)
from services.upsell_engine import get_upsell_suggestion


TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "recommend_restaurants",
            "description": "Подобрать 1–2 подходящих ресторана MK Family с объяснением почему.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query_text": {"type": "string", "description": "Пожелания гостя (RU/KZ)."},
                    "spicy": {"type": "boolean"},
                    "kids": {"type": "boolean"},
                    "vegetarian": {"type": "boolean"},
                    "max_price": {"type": "integer"},
                    "fulfillment_type": {"type": "string", "enum": ["delivery", "pickup"]},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 4},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_menu",
            "description": "Гибридный поиск по 763 позициям меню (с проверкой неверного ресторана, горячего чая и аллергенов).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "restaurant": {"type": "string", "description": "Точное имя бренда: Taksim Fast Food, Wok Point, Friday, NAN Cakes&Bakes, AFSONA, Afsona Family, Sarqyt, Traveler's Coffee."},
                    "max_price": {"type": "integer"},
                    "spicy": {"type": "boolean"},
                    "strict_no_spicy": {"type": "boolean"},
                    "exclude_allergens": {"type": "array", "items": {"type": "string"}},
                    "vegetarian_only": {"type": "boolean"},
                    "kids_only": {"type": "boolean"},
                    "proteins": {"type": "array", "items": {"type": "string"}},
                    "dish_types": {"type": "array", "items": {"type": "string"}},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 12},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "build_budget_set",
            "description": "Детерминированно собрать сбалансированный набор блюд под бюджет и число гостей (или честно сообщить о нереальном бюджете).",
            "parameters": {
                "type": "object",
                "properties": {
                    "budget_kzt": {"type": "integer"},
                    "people": {"type": "integer", "minimum": 1, "maximum": 30},
                    "restaurant": {"type": "string"},
                    "query_hint": {"type": "string"},
                    "spicy": {"type": "boolean"},
                    "strict_no_spicy": {"type": "boolean"},
                    "exclude_allergens": {"type": "array", "items": {"type": "string"}},
                    "vegetarian_only": {"type": "boolean"},
                    "kids_only": {"type": "boolean"},
                    "proteins": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["budget_kzt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_dish_safety",
            "description": "Проверить конкретное блюдо на аллергены, остроту (вкл. перчик рядом!) и расхождение названия/описания.",
            "parameters": {
                "type": "object",
                "properties": {
                    "dish_id_or_name": {"type": "string"},
                    "allergies": {"type": "array", "items": {"type": "string"}},
                    "exclusions": {"type": "array", "items": {"type": "string"}},
                    "strict_no_spicy": {"type": "boolean"},
                },
                "required": ["dish_id_or_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_upsell_suggestion",
            "description": "Подобрать ровно 1 комплементарную допродажу из того же ресторана с учётом бюджета и upsell_declined.",
            "parameters": {
                "type": "object",
                "properties": {
                    "restaurant": {"type": "string"},
                    "budget_kzt": {"type": "integer"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "decline_upsell",
            "description": "Зафиксировать отказ гостя от допродаж (больше не предлагать в этом заказе).",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_availability_and_time",
            "description": "Проверить часы всех филиалов ресторана (вкл. 2 филиала Traveler's Coffee и переход через полночь), окно доставки 10:00–24:00 и правило min_minutes=60.",
            "parameters": {
                "type": "object",
                "properties": {
                    "restaurant": {"type": "string"},
                    "fulfillment_type": {"type": "string", "enum": ["delivery", "pickup"]},
                    "requested_time": {"type": "string"},
                },
                "required": ["restaurant"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_delivery",
            "description": "Посчитать стоимость доставки и остаток до бесплатной (7 000 ₸ город / 15 000 ₸ пригород).",
            "parameters": {
                "type": "object",
                "properties": {
                    "subtotal_kzt": {"type": "integer"},
                    "zone": {"type": "string", "enum": ["city", "suburb"]},
                    "address": {"type": "string"},
                    "fulfillment_type": {"type": "string", "enum": ["delivery", "pickup"]},
                },
                "required": ["subtotal_kzt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_to_cart",
            "description": "Добавить блюдо в корзину по точному ID (MK001–MK763). Цена всегда берётся из SQLite.",
            "parameters": {
                "type": "object",
                "properties": {
                    "dish_id": {"type": "string"},
                    "quantity": {"type": "integer", "minimum": 1, "maximum": 50},
                    "special_request": {"type": "string"},
                },
                "required": ["dish_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_cart_item",
            "description": "Изменить количество позиции в корзине (0 — удалить).",
            "parameters": {
                "type": "object",
                "properties": {
                    "dish_id": {"type": "string"},
                    "quantity": {"type": "integer", "minimum": 0, "maximum": 50},
                },
                "required": ["dish_id", "quantity"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_cart",
            "description": "Получить текущую корзину, сгруппированную по ресторанам (Split-Cart) с отдельным расчётом доставки.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "clear_cart",
            "description": "Полностью очистить корзину.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_checkout_details",
            "description": "Сохранить и провалидировать параметры оформления: способ, зона, адрес, филиал, время, оплата, имя, тестовый телефон.",
            "parameters": {
                "type": "object",
                "properties": {
                    "fulfillment_type": {"type": "string", "enum": ["delivery", "pickup"]},
                    "delivery_zone": {"type": "string", "enum": ["city", "suburb"]},
                    "delivery_address": {"type": "string"},
                    "pickup_branch": {"type": "string"},
                    "requested_time": {"type": "string"},
                    "payment_method": {"type": "string", "enum": ["cash", "kaspi_qr_stub", "card_on_delivery"]},
                    "customer_name": {"type": "string"},
                    "customer_phone": {"type": "string"},
                    "operator_notes": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_order_preview",
            "description": "Получить сводку заказа и список недостающих полей перед финальным подтверждением.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_order",
            "description": "Оформить заказ и передать оператору. Вызывать ТОЛЬКО при явном согласии гостя (confirmed=true).",
            "parameters": {
                "type": "object",
                "properties": {
                    "confirmed": {"type": "boolean"},
                },
                "required": ["confirmed"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_to_operator",
            "description": "Передать вопрос оператору (аллергия, расхождение описания, спецзапрос, жалоба).",
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {"type": "string", "enum": ["allergy", "data_mismatch", "custom_request", "payment_question", "operator_requested"]},
                    "summary": {"type": "string"},
                    "dish_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["reason", "summary"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "log_unmatched_query",
            "description": "Записать запрос, который не нашёлся в меню, для бизнес-аналитики в /dashboard.",
            "parameters": {
                "type": "object",
                "properties": {
                    "raw_query": {"type": "string"},
                    "reason": {"type": "string", "enum": ["dish_not_found", "wrong_restaurant", "budget_impossible", "closed_time", "allergy_uncertain"]},
                    "requested_restaurant": {"type": "string"},
                    "suggested_alternatives": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["raw_query", "reason"],
            },
        },
    },
]


def extract_grounding_from_result(data: Any, ids_out: set[str], prices_out: set[int]) -> None:
    """Рекурсивно собирает все реальные dish_id и price/sum значения из ответов тулов."""
    if isinstance(data, dict):
        if "id" in data and isinstance(data["id"], str) and data["id"].startswith("MK"):
            ids_out.add(data["id"].upper())
        if "dish_id" in data and isinstance(data["dish_id"], str) and data["dish_id"].startswith("MK"):
            ids_out.add(data["dish_id"].upper())
        for k, v in data.items():
            if isinstance(v, int) and not isinstance(v, bool):
                if any(tok in k for tok in ("price", "total", "subtotal", "fee", "missing", "threshold", "remaining", "over_budget", "amount", "kzt")):
                    prices_out.add(v)
            else:
                extract_grounding_from_result(v, ids_out, prices_out)
    elif isinstance(data, list):
        for item in data:
            extract_grounding_from_result(item, ids_out, prices_out)


def execute_tool(
    name: str,
    args: dict[str, Any],
    session_id: str,
    channel: str = "web",
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Безопасный диспетчер всех тулов."""
    session = load_or_create_session(session_id, channel=channel, db_path=db_path)
    prefs = session.get("preferences", {})
    now_override = session.get("now_override")

    if name == "recommend_restaurants":
        res = recommend_restaurants(
            query_text=args.get("query_text", ""),
            spicy=args.get("spicy", prefs.get("spicy")),
            kids=bool(args.get("kids", prefs.get("kids", False))),
            vegetarian=bool(args.get("vegetarian", prefs.get("vegetarian", False))),
            max_price=args.get("max_price"),
            fulfillment_type=args.get("fulfillment_type", session["checkout"].get("fulfillment_type") or "delivery"),
            now_override=now_override,
            top_k=int(args.get("top_k", 2)),
            db_path=db_path,
        )
        return {"restaurants": res}

    if name == "search_menu":
        return hybrid_search(
            query=args.get("query", ""),
            restaurant=args.get("restaurant"),
            max_price=args.get("max_price"),
            spicy=args.get("spicy", prefs.get("spicy")),
            strict_no_spicy=bool(args.get("strict_no_spicy", prefs.get("strict_no_spicy", False))),
            exclude_allergens=args.get("exclude_allergens") or prefs.get("exclusions"),
            vegetarian_only=bool(args.get("vegetarian_only", prefs.get("vegetarian", False))),
            kids_only=bool(args.get("kids_only", prefs.get("kids", False))),
            proteins=args.get("proteins"),
            dish_types=args.get("dish_types"),
            limit=int(args.get("limit", 8)),
            session_id=session_id,
            db_path=db_path,
        )

    if name == "build_budget_set":
        return build_budget_set(
            budget_kzt=int(args["budget_kzt"]),
            people=int(args.get("people", prefs.get("people") or 1)),
            restaurant=args.get("restaurant"),
            query_hint=args.get("query_hint", ""),
            spicy=args.get("spicy", prefs.get("spicy")),
            strict_no_spicy=bool(args.get("strict_no_spicy", prefs.get("strict_no_spicy", False))),
            exclude_allergens=args.get("exclude_allergens") or prefs.get("exclusions"),
            vegetarian_only=bool(args.get("vegetarian_only", prefs.get("vegetarian", False))),
            kids_only=bool(args.get("kids_only", prefs.get("kids", False))),
            proteins=args.get("proteins"),
            session_id=session_id,
            db_path=db_path,
        )

    if name == "check_dish_safety":
        return check_dish_safety(
            dish_id_or_name=args["dish_id_or_name"],
            allergies=args.get("allergies") or prefs.get("allergies"),
            exclusions=args.get("exclusions") or prefs.get("exclusions"),
            strict_no_spicy=bool(args.get("strict_no_spicy", prefs.get("strict_no_spicy", False))),
            db_path=db_path,
        )

    if name == "get_upsell_suggestion":
        res = get_upsell_suggestion(
            cart_items=session["cart"],
            restaurant=args.get("restaurant"),
            budget_kzt=args.get("budget_kzt", prefs.get("budget_kzt")),
            zone=session["checkout"].get("delivery_zone"),
            fulfillment_type=session["checkout"].get("fulfillment_type") or "delivery",
            upsell_declined=session["upsell_declined"],
            already_offered_ids=session["upsell_offered_ids"],
            spicy=prefs.get("spicy"),
            strict_no_spicy=bool(prefs.get("strict_no_spicy", False)),
            exclude_allergens=prefs.get("exclusions"),
            vegetarian_only=bool(prefs.get("vegetarian", False)),
            db_path=db_path,
        )
        if res.get("offered") and res.get("item"):
            mark_upsell_offered(session_id, res["item"]["id"], db_path=db_path)
        return res

    if name == "decline_upsell":
        return decline_upsell(session_id, db_path=db_path)

    if name == "check_availability_and_time":
        return check_availability_and_time(
            restaurant=args["restaurant"],
            fulfillment_type=args.get("fulfillment_type", session["checkout"].get("fulfillment_type") or "delivery"),
            requested_time=args.get("requested_time"),
            now_override=now_override,
            db_path=db_path,
        )

    if name == "calculate_delivery":
        return calculate_delivery_for_subtotal(
            subtotal_kzt=int(args["subtotal_kzt"]),
            zone=args.get("zone", session["checkout"].get("delivery_zone")),
            address=args.get("address", session["checkout"].get("delivery_address")),
            fulfillment_type=args.get("fulfillment_type", session["checkout"].get("fulfillment_type") or "delivery"),
            db_path=db_path,
        )

    if name == "add_to_cart":
        return add_to_cart(
            session_id=session_id,
            dish_id=args["dish_id"],
            quantity=int(args.get("quantity", 1)),
            special_request=args.get("special_request", ""),
            db_path=db_path,
        )

    if name == "update_cart_item":
        return update_cart_item(
            session_id=session_id,
            dish_id=args["dish_id"],
            quantity=int(args["quantity"]),
            db_path=db_path,
        )

    if name == "get_cart":
        return get_cart_summary(session_id, db_path=db_path)

    if name == "clear_cart":
        return clear_cart(session_id, db_path=db_path)

    if name == "set_checkout_details":
        return set_checkout_details(
            session_id=session_id,
            fulfillment_type=args.get("fulfillment_type"),
            delivery_zone=args.get("delivery_zone"),
            delivery_address=args.get("delivery_address"),
            pickup_branch=args.get("pickup_branch"),
            requested_time=args.get("requested_time"),
            payment_method=args.get("payment_method"),
            customer_name=args.get("customer_name"),
            customer_phone=args.get("customer_phone"),
            operator_notes=args.get("operator_notes"),
            db_path=db_path,
        )

    if name == "get_order_preview":
        return get_order_preview(session_id, db_path=db_path)

    if name == "create_order":
        return create_order(
            session_id=session_id,
            confirmed=bool(args.get("confirmed", False)),
            db_path=db_path,
        )

    if name == "escalate_to_operator":
        return escalate_to_operator(
            session_id=session_id,
            reason=args["reason"],
            summary=args["summary"],
            dish_ids=args.get("dish_ids") or [],
            channel=channel,
            db_path=db_path,
        )

    if name == "log_unmatched_query":
        log_unmatched_query(
            session_id=session_id,
            raw_query=args["raw_query"],
            reason=args["reason"],
            requested_restaurant=args.get("requested_restaurant"),
            suggested_alternatives=args.get("suggested_alternatives") or [],
            db_path=db_path,
        )
        return {"ok": True}

    return {"ok": False, "error": f"Неизвестный инструмент: {name}"}
