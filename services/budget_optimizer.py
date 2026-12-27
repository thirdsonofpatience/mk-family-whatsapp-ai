"""Детерминированный подбор сбалансированного набора блюд под бюджет и число гостей.
Защита от нереального бюджета (напр., 500 ₸ на троих) с самым дешёвым реальным вариантом.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from db.database import get_connection
from services.schedule_and_delivery import get_delivery_config
from services.search_engine import (
    _passes_exclusions,
    log_unmatched_query,
    recommend_restaurants,
    row_to_dish_dict,
)
from services.text_norm import format_kzt, norm_text


def _fetch_eligible_rows(
    restaurant: str,
    spicy: bool | None,
    strict_no_spicy: bool,
    exclude_allergens: list[str],
    vegetarian_only: bool,
    kids_only: bool,
    proteins: list[str],
    db_path: Path | None = None,
) -> list[Any]:
    conn = get_connection(db_path)
    try:
        where = ["restaurant = ?", "duplicate_of_id IS NULL", "dish_type != 'sauce'"]
        params: list[Any] = [restaurant]
        if spicy is False:
            where.append("is_spicy_effective = 0")
        elif spicy is True:
            where.append("is_spicy_effective = 1")
        if vegetarian_only:
            where.append("is_vegetarian_candidate = 1")
        if kids_only:
            where.append("is_kids_menu = 1")

        rows = conn.execute(
            f"SELECT * FROM menu_items WHERE {' AND '.join(where)} ORDER BY price_kzt ASC;",
            params,
        ).fetchall()
    finally:
        conn.close()

    out: list[Any] = []
    rows = sorted(rows, key=lambda r: (0 if r["dish_type"] in ("main", "combo") else 1, int(r["price_kzt"])))
    for r in rows:
        ok, _ = _passes_exclusions(r, exclude_allergens)
        if not ok:
            continue
        if strict_no_spicy and spicy is False and r["contains_pepper_on_side"]:
            # Сначала постараемся без перчика рядом (проверим fallback ниже при пустоте)
            continue
        if proteins:
            p_tags = set(json.loads(r["protein_tags_json"]))
            # Напитки/гарниры/салаты/десерты не отсекаем по белку
            if r["dish_type"] in ("main", "combo") and not any(norm_text(p) in p_tags for p in proteins):
                continue
        out.append(r)
    return out


def _pick_cheapest_realistic_meal(
    restaurant: str | None,
    people: int,
    spicy: bool | None,
    strict_no_spicy: bool,
    exclude_allergens: list[str],
    vegetarian_only: bool,
    db_path: Path | None = None,
) -> dict[str, Any] | None:
    """Находит самый бюджетный РЕАЛЬНЫЙ сытный вариант (main/soup/breakfast/combo) × people."""
    conn = get_connection(db_path)
    try:
        where = [
            "duplicate_of_id IS NULL",
            "dish_type IN ('main', 'soup', 'breakfast', 'combo')",
        ]
        params: list[Any] = []
        if restaurant:
            where.append("restaurant = ?")
            params.append(restaurant)
        if spicy is False:
            where.append("is_spicy_effective = 0")
            if strict_no_spicy:
                where.append("contains_pepper_on_side = 0")
        elif spicy is True:
            where.append("is_spicy_effective = 1")
        if vegetarian_only:
            where.append("is_vegetarian_candidate = 1")

        rows = conn.execute(
            f"SELECT * FROM menu_items WHERE {' AND '.join(where)} ORDER BY price_kzt ASC LIMIT 50;",
            params,
        ).fetchall()
    finally:
        conn.close()

    for r in rows:
        ok, _ = _passes_exclusions(r, exclude_allergens)
        if not ok:
            continue
        # Предпочитаем сытные main/combo/breakfast с нормальным весом, либо суп если дешевле ничего нет
        if r["dish_type"] in ("main", "combo", "breakfast") and (r["weight_g"] or 250) >= 200:
            dish = row_to_dish_dict(r)
            qty = max(1, (people + dish["serves_people"] - 1) // max(1, dish["serves_people"]))
            return {
                "restaurant": dish["restaurant"],
                "items": [{**dish, "quantity": qty, "line_total_kzt": dish["price_kzt"] * qty}],
                "total_kzt": dish["price_kzt"] * qty,
                "note": f"Самый бюджетный реальный сытный вариант: {qty} × {dish['name']} ({dish['id']}).",
            }
    if rows:
        for r in rows:
            ok, _ = _passes_exclusions(r, exclude_allergens)
            if ok:
                dish = row_to_dish_dict(r)
                qty = people
                return {
                    "restaurant": dish["restaurant"],
                    "items": [{**dish, "quantity": qty, "line_total_kzt": dish["price_kzt"] * qty}],
                    "total_kzt": dish["price_kzt"] * qty,
                    "note": f"Самый дешёвый вариант из меню (суп/лёгкое): {qty} × {dish['name']} ({dish['id']}).",
                }
    return None


def _pack_plan_for_restaurant(
    restaurant: str,
    rows: list[Any],
    people: int,
    budget_kzt: int,
    want_drink: bool = True,
    prefer_breakfast: bool = False,
) -> dict[str, Any] | None:
    """Собирает сбалансированный набор в одном ресторане СТРОГО с sum <= budget_kzt."""
    if not rows:
        return None

    # Предпочитаем позиции без data_warning при прочих равных
    def _sort_pref(r: Any) -> tuple[int, int, int]:
        return (1 if r["data_warning"] else 0, r["contains_pepper_on_side"], int(r["price_kzt"]))

    combos = sorted([r for r in rows if r["dish_type"] == "combo"], key=lambda r: (abs(r["serves_people"] - people), _sort_pref(r)))
    mains_only = sorted([r for r in rows if r["dish_type"] in ("main", "kids")], key=_sort_pref)
    breakfasts_only = sorted([r for r in rows if r["dish_type"] == "breakfast"], key=_sort_pref)
    mains = (breakfasts_only + mains_only) if prefer_breakfast else (mains_only if mains_only else breakfasts_only)
    soups = sorted([r for r in rows if r["dish_type"] == "soup"], key=_sort_pref)
    salads = sorted([r for r in rows if r["dish_type"] == "salad"], key=_sort_pref)
    sides = sorted([r for r in rows if r["dish_type"] in ("side", "bakery")], key=_sort_pref)
    drinks = sorted([r for r in rows if r["dish_type"] == "drink"], key=_sort_pref)
    desserts = sorted([r for r in rows if r["dish_type"] == "dessert"], key=_sort_pref)

    candidates: list[dict[str, Any]] = []

    def _finalize(selected: dict[str, dict[str, Any]], strategy: str, servings: int) -> dict[str, Any]:
        items_list = list(selected.values())
        total = sum(i["line_total_kzt"] for i in items_list)
        types = {i["dish_type"] for i in items_list}
        variety = len(types)
        util = total / max(1, budget_kzt)
        # Приоритет: полное покрытие людей -> отсутствие data_warning -> разнообразие -> хорошее использование бюджета
        warn_penalty = sum(1 for i in items_list if i["data_warning"]) * 4.0
        pepper_penalty = sum(1 for i in items_list if i["contains_pepper_on_side"]) * 1.5
        score = (
            min(servings, people) * 20.0
            + (10.0 if servings >= people else -15.0)
            + variety * 3.0
            + (util * 8.0 if util <= 1.0 else -100.0)
            - warn_penalty
            - pepper_penalty
        )
        return {
            "restaurant": restaurant,
            "strategy": strategy,
            "servings_covered": servings,
            "items": items_list,
            "total_kzt": total,
            "remaining_kzt": budget_kzt - total,
            "score": round(score, 2),
        }

    def _add(selected: dict[str, dict[str, Any]], row: Any, qty: int = 1) -> int:
        did = row["id"]
        price = int(row["price_kzt"])
        if did in selected:
            selected[did]["quantity"] += qty
            selected[did]["line_total_kzt"] = selected[did]["quantity"] * price
        else:
            d = row_to_dish_dict(row)
            selected[did] = {**d, "quantity": qty, "line_total_kzt": price * qty}
        return price * qty

    def _top_up(selected: dict[str, dict[str, Any]], rem: int, servings: int) -> tuple[int, int]:
        # Сначала добавляем недостающих гостей через сытное основное/суп
        if servings < people:
            for pool in (mains, soups):
                for r in pool:
                    while servings < people and int(r["price_kzt"]) <= rem:
                        rem -= _add(selected, r, 1)
                        servings += max(1, int(r["serves_people"]))

        # Если есть запас бюджета — добавляем салат / гарнир / напитки / десерт (не больше 1 шт на вид для разнообразия)
        extras_order = [salads, soups, sides, drinks if want_drink else [], desserts]
        for pool in extras_order:
            if not pool:
                continue
            for r in pool:
                p = int(r["price_kzt"])
                # Не переплачиваем всю сдачу за 1 дорогущий литровый/банкетный десерт при маленьком остатке
                if p <= rem and r["id"] not in selected:
                    # Для напитков стараемся взять поближе к количеству гостей (либо 1 л напиток!)
                    if r["dish_type"] == "drink" and (r["volume_ml"] or 0) < 900 and people >= 2 and p * people <= rem:
                        rem -= _add(selected, r, people)
                    else:
                        rem -= _add(selected, r, 1)
                    break
        return rem, servings

    # Стратегия A: комбо-набор (если есть в пределах бюджета)
    for combo in combos[:4]:
        c_price = int(combo["price_kzt"])
        if c_price <= budget_kzt:
            sel: dict[str, dict[str, Any]] = {}
            rem = budget_kzt - _add(sel, combo, 1)
            serv = max(1, int(combo["serves_people"]))
            rem, serv = _top_up(sel, rem, serv)
            candidates.append(_finalize(sel, "combo", serv))

    # Стратегия B: сбалансированный набор (разные основные блюда по цене около budget/people)
    if mains:
        target_per_main = (budget_kzt * (0.72 if want_drink else 0.85)) / max(1, people)
        # Отбираем основные блюда ближе к target_per_main (не вылезая за бюджет!)
        sorted_by_fit = sorted(
            [r for r in mains if int(r["price_kzt"]) <= budget_kzt],
            key=lambda r: (abs(int(r["price_kzt"]) - target_per_main), _sort_pref(r)),
        )
        sel_b: dict[str, dict[str, Any]] = {}
        rem_b = budget_kzt
        serv_b = 0
        for r in sorted_by_fit:
            if serv_b >= people:
                break
            p = int(r["price_kzt"])
            if p <= rem_b:
                rem_b -= _add(sel_b, r, 1)
                serv_b += max(1, int(r["serves_people"]))
        if sel_b:
            rem_b, serv_b = _top_up(sel_b, rem_b, serv_b)
            candidates.append(_finalize(sel_b, "balanced", serv_b))

    # Стратегия C: экономичный набор (самые доступные сытные блюда — гарантирует покрытие гостей!)
    if mains or soups:
        sel_c: dict[str, dict[str, Any]] = {}
        rem_c = budget_kzt
        serv_c = 0
        base_pool = mains if mains else soups
        for r in base_pool:
            while serv_c < people and int(r["price_kzt"]) <= rem_c:
                rem_c -= _add(sel_c, r, 1)
                serv_c += max(1, int(r["serves_people"]))
            if serv_c >= people:
                break
        if sel_c:
            rem_c, serv_c = _top_up(sel_c, rem_c, serv_c)
            candidates.append(_finalize(sel_c, "economy", serv_c))

    valid = [c for c in candidates if c["total_kzt"] <= budget_kzt and c["items"]]
    if not valid:
        return None
    valid.sort(key=lambda c: c["score"], reverse=True)
    return valid[0]


def build_budget_set(
    budget_kzt: int,
    people: int = 1,
    restaurant: str | None = None,
    query_hint: str = "",
    spicy: bool | None = None,
    strict_no_spicy: bool = False,
    exclude_allergens: list[str] | None = None,
    vegetarian_only: bool = False,
    kids_only: bool = False,
    proteins: list[str] | None = None,
    session_id: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Собирает оптимальный набор из реального меню под бюджет и число людей."""
    budget = max(0, int(budget_kzt))
    ppl = max(1, int(people))
    exclusions = [e.strip() for e in (exclude_allergens or []) if e and e.strip()]
    p_list = [p.strip() for p in (proteins or []) if p and p.strip()]
    cfg = get_delivery_config(db_path)

    if restaurant:
        target_rests = [restaurant]
    else:
        recs = recommend_restaurants(
            query_text=query_hint,
            spicy=spicy,
            kids=kids_only,
            vegetarian=vegetarian_only,
            max_price=budget if budget >= 1000 else None,
            top_k=4,
            db_path=db_path,
        )
        target_rests = [r["name"] for r in recs]

    plans: list[dict[str, Any]] = []
    for rest_name in target_rests:
        rows = _fetch_eligible_rows(
            restaurant=rest_name,
            spicy=spicy,
            strict_no_spicy=strict_no_spicy,
            exclude_allergens=exclusions,
            vegetarian_only=vegetarian_only,
            kids_only=kids_only,
            proteins=p_list,
            db_path=db_path,
        )
        # Если строгий фильтр «без перчика рядом» ничего не оставил — аккуратно ослабляем с пометкой
        if not rows and strict_no_spicy and spicy is False:
            rows = _fetch_eligible_rows(
                restaurant=rest_name,
                spicy=False,
                strict_no_spicy=False,
                exclude_allergens=exclusions,
                vegetarian_only=vegetarian_only,
                kids_only=kids_only,
                proteins=p_list,
                db_path=db_path,
            )
        prefer_bf = any(
            k in norm_text(query_hint)
            for k in ("завтрак", "утро", "утрен", "каш", "сырник", "омлет", "блин", "вафл", "круассан", "панкеик", "тангы")
        )
        plan = _pack_plan_for_restaurant(rest_name, rows, ppl, budget, prefer_breakfast=prefer_bf)
        if plan:
            plan["free_delivery_city_missing_kzt"] = max(0, cfg["free_from_city_kzt"] - plan["total_kzt"])
            plan["free_delivery_suburb_missing_kzt"] = max(0, cfg["free_from_suburb_kzt"] - plan["total_kzt"])
            plan["warnings"] = [
                f"[{i['id']}] {i['name']}: {i['data_warning']}"
                for i in plan["items"]
                if i["data_warning"]
            ]
            plan["pepper_on_side_items"] = [
                f"[{i['id']}] {i['name']} — подаётся с острым перчиком (можно попросить без него)"
                for i in plan["items"]
                if i["contains_pepper_on_side"]
            ]
            plans.append(plan)

    plans.sort(key=lambda p: p["score"], reverse=True)
    full_plans = [p for p in plans if p["servings_covered"] >= ppl]

    # Если бюджет нереально мал (например 500 ₸ на троих!) — честный отказ + минимальный реальный вариант
    if not full_plans:
        cheapest = _pick_cheapest_realistic_meal(
            restaurant=restaurant,
            people=ppl,
            spicy=spicy,
            strict_no_spicy=strict_no_spicy,
            exclude_allergens=exclusions,
            vegetarian_only=vegetarian_only,
            db_path=db_path,
        )
        # Даже если среди ограничений нашёлся 1 суп для 1 человека, помечаем honest status
        if session_id:
            log_unmatched_query(
                session_id=session_id,
                raw_query=f"бюджет {budget} ₸ на {ppl} чел. ({query_hint or restaurant or 'любой ресторан'})",
                reason="budget_impossible",
                requested_restaurant=restaurant,
                suggested_alternatives=[f"{i['name']} ({i['price_kzt']} ₸)" for i in (cheapest["items"] if cheapest else [])],
                db_path=db_path,
            )
        return {
            "possible": False,
            "status": "budget_impossible",
            "budget_kzt": budget,
            "people": ppl,
            "message": (
                f"На {format_kzt(budget)} накормить {ppl} чел. по реальному меню MK Family невозможно "
                f"(минимальный сытный вариант стоит {format_kzt(cheapest['total_kzt']) if cheapest else 'дороже'})."
            ),
            "cheapest_realistic_option": cheapest,
            "partial_plans": plans[:1],
            "allergy_disclaimer": (
                "Важно: состав соусов/специй в базе неполный — при аллергии оператор уточнит на кухне."
                if exclusions else ""
            ),
        }

    best = full_plans[0]
    alt = full_plans[1] if len(full_plans) > 1 else None
    return {
        "possible": True,
        "status": "ok",
        "budget_kzt": budget,
        "people": ppl,
        "plan": best,
        "alternative_plan": alt,
        "final_price_note": cfg["final_price_note"],
        "allergy_disclaimer": (
            "Важно: описание на сайте не является полным составом (соусы и специи часто не расписаны). "
            "При аллергии мы не гарантируем отсутствие следов аллергенов и передадим вопрос оператору."
            if exclusions else ""
        ),
    }
