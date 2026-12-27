"""Умные допродажи (Upsell): строго 1 комплементарная позиция из ТОГО ЖЕ ресторана,
не превышает бюджет без явного согласия и останавливается навсегда после отказа.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from db.database import get_connection
from services.schedule_and_delivery import get_delivery_config
from services.search_engine import _passes_exclusions, row_to_dish_dict
from services.text_norm import format_kzt, norm_text


def _preferred_pairing(cart_items: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    """Возвращает (желаемые dish_type, ключевые слова приоритета) по составу корзины."""
    types = {i.get("dish_type", "main") for i in cart_items}
    names = " ".join(norm_text(i.get("name", "")) for i in cart_items)

    # Плов / бешбармак / шашлык / казахская и восточная кухня
    if any(k in names for k in ("плов", "бешбармак", "шашлык", "лагман", "манты", "куырдак", "кебаб", "донер", "дурум")):
        return ["drink", "salad", "bakery"], ["аиран", "компот", "морс", "аис ти", "лимонад", "кола", "лепешк", "ачичук", "баурсак"]
    if types == {"drink"}:
        return ["dessert", "bakery", "snack"], ["круассан", "чизкеик", "пахлав", "торт", "сырник", "симит", "улитк"]
    if types == {"dessert"}:
        return ["drink"], ["капучино", "латте", "американо", "чаи", "лимонад", "компот", "морс", "вода"]
    if "soup" in types and "main" not in types:
        return ["bakery", "salad", "drink"], ["лепешк", "багет", "чиабатт", "хлеб", "баурсак", "аиран", "компот"]
    if "main" in types or "combo" in types or "breakfast" in types or "kids" in types:
        return ["drink", "dessert", "salad"], ["аиран", "компот", "морс", "аис ти", "лимонад", "капучино", "сок", "кола", "чизкеик", "пахлав"]
    return ["drink", "dessert", "bakery"], ["лимонад", "компот", "аиран", "сок", "круассан"]


def get_upsell_suggestion(
    cart_items: list[dict[str, Any]],
    restaurant: str | None = None,
    budget_kzt: int | None = None,
    zone: str | None = None,
    fulfillment_type: str = "delivery",
    upsell_declined: bool = False,
    already_offered_ids: list[str] | None = None,
    spicy: bool | None = None,
    strict_no_spicy: bool = False,
    exclude_allergens: list[str] | None = None,
    vegetarian_only: bool = False,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Предлагает ровно 1 подходящую позицию из того же ресторана с соблюдением всех правил."""
    if upsell_declined:
        return {
            "offered": False,
            "reason": "user_declined_earlier",
            "message": "Гость уже отказался от допродажи — больше не предлагать.",
        }
    if not cart_items:
        return {"offered": False, "reason": "empty_cart"}

    # Выбираем целевой ресторан (тот, куда можно добавить к заказу, по умолчанию основной / первый)
    cart_by_rest: dict[str, list[dict[str, Any]]] = {}
    for item in cart_items:
        cart_by_rest.setdefault(item["restaurant"], []).append(item)

    target_rest = restaurant if (restaurant and restaurant in cart_by_rest) else max(
        cart_by_rest.keys(),
        key=lambda r: sum(int(i["price_kzt"]) * int(i.get("quantity", 1)) for i in cart_by_rest[r]),
    )
    rest_items = cart_by_rest[target_rest]
    rest_subtotal = sum(int(i["price_kzt"]) * int(i.get("quantity", 1)) for i in rest_items)
    total_cart = sum(int(i["price_kzt"]) * int(i.get("quantity", 1)) for i in cart_items)

    in_cart_ids = {i["id"] for i in cart_items}
    offered_set = set(already_offered_ids or [])
    exclusions = [e.strip() for e in (exclude_allergens or []) if e and e.strip()]

    cfg = get_delivery_config(db_path)
    threshold = None
    missing_for_free = 0
    if fulfillment_type == "delivery":
        threshold = cfg["free_from_suburb_kzt"] if zone == "suburb" else cfg["free_from_city_kzt"]
        missing_for_free = max(0, threshold - rest_subtotal)

    pref_types, pref_keywords = _preferred_pairing(rest_items)
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT * FROM menu_items
            WHERE restaurant = ? AND duplicate_of_id IS NULL AND dish_type != 'sauce'
            ORDER BY price_kzt ASC;
            """,
            (target_rest,),
        ).fetchall()
    finally:
        conn.close()

    # Фильтруем допустимых кандидатов
    eligible: list[tuple[Any, float]] = []
    for r in rows:
        if r["id"] in in_cart_ids or r["id"] in offered_set:
            continue
        if r["dish_type"] not in pref_types:
            continue
        if spicy is False and r["is_spicy_effective"]:
            continue
        if strict_no_spicy and (r["is_spicy_effective"] or r["contains_pepper_on_side"]):
            continue
        if vegetarian_only and not r["is_vegetarian_candidate"]:
            continue
        ok, _ = _passes_exclusions(r, exclusions)
        if not ok:
            continue
        # Не предлагаем слишком дорогие литровые сеты/коробки в качестве допродажи, если нет смысла по бесплатной доставке
        if r["data_warning"]:
            continue

        n = norm_text(r["name"])
        score = 0.0
        # Приоритет типа блюда
        type_idx = pref_types.index(r["dish_type"])
        score += (3 - type_idx) * 10.0
        # Приоритет смысловой пары
        for kw_idx, kw in enumerate(pref_keywords):
            if kw in n:
                score += max(2.0, 12.0 - kw_idx)
                break
        # Небольшой бонус за разумную цену (лёгкая допродажа)
        p = int(r["price_kzt"])
        if 400 <= p <= 1600:
            score += 5.0
        elif p <= 2500:
            score += 2.0
        # Бонус, если позиция идеально добивает бесплатную доставку
        if missing_for_free > 0 and p >= missing_for_free and p <= missing_for_free + 900:
            score += 8.0

        eligible.append((r, score))

    if not eligible:
        return {"offered": False, "reason": "no_matching_item", "restaurant": target_rest}

    # Правило бюджета: сначала строго ищем то, что ПОМЕЩАЕТСЯ в остаток бюджета
    if budget_kzt is not None:
        remaining = max(0, int(budget_kzt) - total_cart)
        within_budget = [(r, s) for r, s in eligible if int(r["price_kzt"]) <= remaining]
        if within_budget:
            within_budget.sort(key=lambda x: (x[1], -int(x[0]["price_kzt"])), reverse=True)
            best_row = within_budget[0][0]
            dish = row_to_dish_dict(best_row)
            return {
                "offered": True,
                "restaurant": target_rest,
                "item": dish,
                "exceeds_budget": False,
                "requires_explicit_consent": False,
                "unlocks_free_delivery": bool(missing_for_free > 0 and dish["price_kzt"] >= missing_for_free),
                "new_total_kzt": total_cart + dish["price_kzt"],
                "pitch": (
                    f"К заказу из {target_rest} отлично подойдёт *{dish['name']}*"
                    f"{' (' + dish['portion'] + ')' if dish['portion'] else ''} — {format_kzt(dish['price_kzt'])} "
                    f"[{dish['id']}]. В ваш бюджет {format_kzt(budget_kzt)} укладывается!"
                ),
            }

        # Если в бюджет не помещается, НО может открыть бесплатную доставку (экономия >= 600 ₸)
        if missing_for_free > 0:
            unlock_opts = [
                (r, s)
                for r, s in eligible
                if missing_for_free <= int(r["price_kzt"]) <= missing_for_free + 1000
                and int(r["price_kzt"]) - remaining <= 1800
            ]
            if unlock_opts:
                unlock_opts.sort(key=lambda x: (int(x[0]["price_kzt"]), -x[1]))
                best_row = unlock_opts[0][0]
                dish = row_to_dish_dict(best_row)
                over_by = (total_cart + dish["price_kzt"]) - int(budget_kzt)
                return {
                    "offered": True,
                    "restaurant": target_rest,
                    "item": dish,
                    "exceeds_budget": True,
                    "over_budget_by_kzt": over_by,
                    "requires_explicit_consent": True,
                    "unlocks_free_delivery": True,
                    "new_total_kzt": total_cart + dish["price_kzt"],
                    "pitch": (
                        f"Если добавить *{dish['name']}* ({format_kzt(dish['price_kzt'])}, [{dish['id']}]) из {target_rest}, "
                        f"это будет на {format_kzt(over_by)} выше вашего бюджета, но доставка станет *бесплатной* "
                        f"(экономия от {format_kzt(cfg['courier_from_kzt'])}). Добавить?"
                    ),
                }

        return {
            "offered": False,
            "reason": "no_item_within_budget",
            "restaurant": target_rest,
        }

    # Без жёсткого бюджета — выбираем лучший комплементарный вариант
    eligible.sort(key=lambda x: (x[1], -int(x[0]["price_kzt"])), reverse=True)
    best_row = eligible[0][0]
    dish = row_to_dish_dict(best_row)
    unlocks = bool(missing_for_free > 0 and dish["price_kzt"] >= missing_for_free)
    extra = (
        " И доставка станет *бесплатной*!"
        if unlocks
        else (
            f" (до бесплатной доставки останется {format_kzt(missing_for_free - dish['price_kzt'])})"
            if (missing_for_free > 0 and missing_for_free > dish["price_kzt"] and threshold is not None)
            else ""
        )
    )
    return {
        "offered": True,
        "restaurant": target_rest,
        "item": dish,
        "exceeds_budget": False,
        "requires_explicit_consent": False,
        "unlocks_free_delivery": unlocks,
        "new_total_kzt": total_cart + dish["price_kzt"],
        "pitch": (
            f"Добавить к заказу из {target_rest} *{dish['name']}*"
            f"{' (' + dish['portion'] + ')' if dish['portion'] else ''} — {format_kzt(dish['price_kzt'])} "
            f"[{dish['id']}]?{extra}"
        ),
    }
