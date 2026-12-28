"""Гибридный поиск по 763 позициям (SQL + FTS5 + rapidfuzz + RRF), проверка безопасности
блюд/аллергий и автозапись ненайденных запросов в unmatched_queries.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz

from db.database import get_connection, transaction
from services.schedule_and_delivery import check_availability_and_time, get_all_restaurants_with_branches
from services.text_norm import (
    RESTAURANT_ALIASES,
    content_tokens,
    detect_restaurant_mention,
    norm_text,
    tokenize,
)


ALLERGEN_COLUMN_MAP: dict[str, str] = {
    "орехи": "nuts_mentioned",
    "арахис": "peanut_mentioned",
    "молочное": "dairy_mentioned",
    "глютен": "gluten_mentioned",
    "яйцо": "egg_mentioned",
    "рыба": "fish_mentioned",
    "морепродукты": "seafood_mentioned",
    "лук": "onion_mentioned",
    "чеснок": "garlic_mentioned",
}

# Высокозначимые слова-«якоря» для детектора "такого блюда точно нет в этом ресторане"
INGREDIENT_OR_DISH_ANCHORS: tuple[str, ...] = (
    "пицц", "суши", "ролл", "ананас", "донер", "дурум", "плов", "лагман",
    "мант", "шашлык", "бургер", "пиде", "рамен", "том ям", "томям", "вок",
    "бешбармак", "куырдак", "баурсак", "самс", "чебурек", "хачапури",
    "кофе", "капучино", "латте", "американо", "раф", "чизкеик", "торт",
    "круассан", "пахлав", "мохито", "лимонад", "компот", "морс", "аиран",
    "кумыс", "шубат", "коже", "стейк", "стеик", "паста", "лазанья",
    "свинин", "сало", "алкогол", "вино", "пиво", "водк", "креветк",
    "осетр", "семг", "лосос", "борщ", "уха", "борщ", "онигири",
    "токпокки", "кимчи", "боул", "поке", "драник", "сырник", "менемен",
    "шакшук", "блин", "вафл", "панкеик", "каш", "хумус", "мезе",
    "цезарь", "греческ", "ачичук",
)


def row_to_dish_dict(row: Any) -> dict[str, Any]:
    """Преобразует sqlite3.Row в чистый сериализуемый словарь с обогащёнными тегами."""
    return {
        "id": row["id"],
        "restaurant": row["restaurant"],
        "category": row["category"],
        "name": row["name"],
        "price_kzt": int(row["price_kzt"]),
        "old_price_kzt": int(row["old_price_kzt"]) if row["old_price_kzt"] is not None else None,
        "portion": row["portion"],
        "weight_g": row["weight_g"],
        "volume_ml": row["volume_ml"],
        "composition": row["composition"],
        "description": row["description"],
        "spiciness": row["spiciness_raw"],
        "spiciness_note": row["spiciness_note"],
        "is_spicy_effective": bool(row["is_spicy_effective"]),
        "contains_pepper_on_side": bool(row["contains_pepper_on_side"]),
        "is_piquant_note": bool(row["is_piquant_note"]),
        "spicy_in_text_conflict": bool(row["spicy_in_text_conflict"]),
        "protein_tags": json.loads(row["protein_tags_json"]),
        "allergen_mentions": json.loads(row["allergen_mentions_json"]),
        "dish_type": row["dish_type"],
        "is_vegetarian_candidate": bool(row["is_vegetarian_candidate"]),
        "is_kids_menu": bool(row["is_kids_menu"]),
        "dairy_mentioned": bool(row["dairy_mentioned"]),
        "onion_mentioned": bool(row["onion_mentioned"]),
        "garlic_mentioned": bool(row["garlic_mentioned"]),
        "serves_people": int(row["serves_people"]),
        "data_warning": row["data_warning"],
        "duplicate_of_id": row["duplicate_of_id"],
        "source_url": row["source_url"],
    }


def get_dish_by_id(dish_id: str, db_path: Path | None = None) -> dict[str, Any] | None:
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM menu_items WHERE UPPER(id) = UPPER(?);",
            (dish_id.strip(),),
        ).fetchone()
        return row_to_dish_dict(row) if row else None
    finally:
        conn.close()


def _load_synonyms_map(db_path: Path | None = None) -> dict[str, list[tuple[str, str]]]:
    conn = get_connection(db_path)
    try:
        rows = conn.execute("SELECT term, canonical, kind FROM synonyms;").fetchall()
        out: dict[str, list[tuple[str, str]]] = {}
        for r in rows:
            out.setdefault(r["term"], []).append((r["canonical"], r["kind"]))
        return out
    finally:
        conn.close()


def expand_query_tokens(query: str, db_path: Path | None = None) -> list[str]:
    """Расширяет токены запроса синонимами из таблицы synonyms (RU/KZ/опечатки)."""
    base = content_tokens(query)
    syn_map = _load_synonyms_map(db_path)
    expanded: list[str] = list(base)
    n = norm_text(query)

    for term, targets in syn_map.items():
        if term in n:
            for canonical, kind in targets:
                if kind == "dish":
                    c_norm = norm_text(canonical)
                    if c_norm and c_norm not in expanded:
                        expanded.append(c_norm)
    return expanded


def _build_fts_query(tokens: list[str]) -> str:
    safe_tokens = [re.sub(r"[^а-яa-z0-9]", "", t) for t in tokens]
    safe_tokens = [t for t in safe_tokens if len(t) >= 2]
    if not safe_tokens:
        return ""
    return " OR ".join(f"{(t[:4] if len(t) == 5 else (t[:5] if len(t) >= 6 else t))}*" for t in safe_tokens[:10])


def _is_hot_tea_request(query: str) -> bool:
    n = norm_text(query)
    if any(k in n for k in ("аис ти", "айс ти", "ice tea", "фьюз", "холодн ча", "холодный ча")):
        return False
    return bool(re.search(r"\bча(?:и|я|ю|ем)\b|\bшаи\b|\bгоряч\w*\s+ча", n))


def _is_hot_tea_item(dish: dict[str, Any]) -> bool:
    cat = norm_text(dish["category"])
    name = norm_text(dish["name"])
    if any(k in name for k in ("аис ти", "фьюз ти", "ice tea")):
        return False
    return ("авторскии чаи" in cat) or ("чаи" in name and dish.get("volume_ml") == 800)


def _passes_exclusions(row: Any, exclude_allergens: list[str]) -> tuple[bool, list[str]]:
    """Возвращает (проходит_ли_фильтр, совпавшие_упоминания)."""
    hits: list[str] = []
    if not exclude_allergens:
        return True, hits
    allergens_in_dish = set(json.loads(row["allergen_mentions_json"]))
    for ex in exclude_allergens:
        ex_norm = norm_text(ex)
        # Если гость написал «орехи» — проверяем и древесные орехи, и арахис
        if ex_norm in ("орех", "орехи"):
            if row["nuts_mentioned"] or row["peanut_mentioned"] or "орехи" in allergens_in_dish or "арахис" in allergens_in_dish:
                hits.append("орехи/арахис")
            continue
        col = ALLERGEN_COLUMN_MAP.get(ex_norm)
        if col and row[col]:
            hits.append(ex_norm)
        elif ex_norm in allergens_in_dish:
            hits.append(ex_norm)
    return len(hits) == 0, hits


def log_unmatched_query(
    session_id: str,
    raw_query: str,
    reason: str,
    requested_restaurant: str | None = None,
    suggested_alternatives: list[str] | None = None,
    db_path: Path | None = None,
) -> None:
    """Логирует ненайденный запрос для бизнес-аналитики в панели оператора."""
    with transaction(db_path) as conn:
        conn.execute(
            """
            INSERT INTO unmatched_queries(
                session_id, raw_query, normalized_query,
                requested_restaurant, reason, suggested_alternatives
            ) VALUES (?, ?, ?, ?, ?, ?);
            """,
            (
                session_id or "system",
                raw_query[:500],
                norm_text(raw_query)[:500],
                requested_restaurant,
                reason,
                json.dumps(suggested_alternatives or [], ensure_ascii=False),
            ),
        )


def _rank_candidates_rrf(
    candidates: list[Any],
    query: str,
    expanded_tokens: list[str],
    fts_ranks: dict[str, int],
) -> list[tuple[Any, float, int]]:
    """Слияние рангов RRF (k=60): SQL exact/stem + FTS5 + rapidfuzz."""
    q_norm = norm_text(query)
    if not q_norm or not expanded_tokens:
        return [(r, 0.0, 0) for r in candidates]

    sql_scores: dict[str, float] = {}
    fuzzy_scores: dict[str, float] = {}
    token_hits_map: dict[str, int] = {}

    for r in candidates:
        did = r["id"]
        name_n = r["name_norm"]
        search_t = r["search_text"]

        hits = 0
        sql_s = 0.0
        if q_norm in name_n:
            sql_s += 5.0
        elif q_norm in search_t:
            sql_s += 2.5
        for tok in expanded_tokens:
            stem = tok[:4] if len(tok) == 5 else (tok[:5] if len(tok) >= 6 else tok)
            if tok in name_n or stem in name_n:
                hits += 1
                sql_s += 2.0
            elif tok in search_t or stem in search_t:
                hits += 1
                sql_s += 1.0
        sql_scores[did] = sql_s
        token_hits_map[did] = hits

        fz_name = fuzz.partial_ratio(q_norm, name_n)
        fz_full = fuzz.token_set_ratio(q_norm, f"{name_n} {r['category'].lower()}")
        fuzzy_scores[did] = max(fz_name, fz_full * 0.92)

    sql_order = sorted(sql_scores.keys(), key=lambda k: sql_scores[k], reverse=True)
    fuzzy_order = sorted(fuzzy_scores.keys(), key=lambda k: fuzzy_scores[k], reverse=True)
    sql_rank = {did: idx + 1 for idx, did in enumerate(sql_order) if sql_scores[did] > 0}
    fuzzy_rank = {did: idx + 1 for idx, did in enumerate(fuzzy_order) if fuzzy_scores[did] >= 60}

    k = 60.0
    scored: list[tuple[Any, float, int]] = []
    for r in candidates:
        did = r["id"]
        rrf = 0.0
        if did in sql_rank:
            rrf += 1.5 / (k + sql_rank[did])
        if did in fts_ranks:
            rrf += 1.2 / (k + fts_ranks[did])
        if did in fuzzy_rank:
            rrf += 1.0 / (k + fuzzy_rank[did])
        # Бонус за долю совпавших токенов + приоритет совпадения в НАЗВАНИИ + штраф за конфликт описания (напр. MK009!)
        if token_hits_map[did] > 0:
            rrf += 0.005 * token_hits_map[did]
        name_hits = sum(
            1 for tok in expanded_tokens
            if (tok[:4] if len(tok) == 5 else (tok[:5] if len(tok) >= 6 else tok)) in name_n
        )
        if name_hits > 0:
            rrf += 0.008 * name_hits
        if r["data_warning"] and "в названии указано" in r["data_warning"]:
            rrf -= 0.015
        if rrf > 0:
            scored.append((r, rrf, token_hits_map[did]))

    scored.sort(key=lambda x: (x[1], -x[0]["price_kzt"]), reverse=True)
    return scored


def _missing_anchor_terms(query: str, dish_rows: list[Any]) -> list[str]:
    """Проверяет, присутствуют ли ключевые якорные слова запроса (напр. 'пицца', 'ананас') в найденных блюдах."""
    q_norm = norm_text(query)
    required_anchors = [a for a in INGREDIENT_OR_DISH_ANCHORS if a in q_norm]
    if not required_anchors:
        return []
    missing_best: list[str] = required_anchors[:]
    for r in dish_rows[:5]:
        text = f"{r['name_norm']} {norm_text(r['category'])} {r['search_text']}"
        # Исключаем сок со вкусом ананаса, если искали пиццу с ананасом
        miss = [a for a in required_anchors if a not in text]
        if len(miss) < len(missing_best):
            missing_best = miss
    return missing_best



def _strip_restaurant_words(query: str, restaurant: str | None) -> str:
    """Убирает название ресторана из текста запроса, чтобы оно не мешало глобальному поиску альтернатив."""
    if not query:
        return ""
    out = query
    target = restaurant or detect_restaurant_mention(query)
    if target:
        for canonical, aliases in RESTAURANT_ALIASES:
            if canonical == target:
                for al in aliases:
                    if canonical == "NAN Cakes&Bakes" and al.strip() == "нан":
                        continue
                    out = re.sub(re.escape(al.strip()), " ", out, flags=re.IGNORECASE)
    out = re.sub(r"\b(?:из|в|от)\s*$", " ", out, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", out).strip()

def hybrid_search(
    query: str = "",
    restaurant: str | None = None,
    max_price: int | None = None,
    min_price: int | None = None,
    spicy: bool | None = None,
    strict_no_spicy: bool = False,
    exclude_allergens: list[str] | None = None,
    vegetarian_only: bool = False,
    kids_only: bool = False,
    proteins: list[str] | None = None,
    dish_types: list[str] | None = None,
    limit: int = 8,
    include_duplicates: bool = False,
    session_id: str | None = None,
    auto_log_unmatched: bool = True,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Выполняет гибридный поиск с честной детекцией отсутствующих блюд/неверного ресторана."""
    exclusions = [e.strip() for e in (exclude_allergens or []) if e and e.strip()]
    query = _strip_restaurant_words(query, restaurant)
    hot_tea_q = _is_hot_tea_request(query)

    conn = get_connection(db_path)
    try:
        where = ["1=1"]
        params: list[Any] = []
        if not include_duplicates:
            where.append("duplicate_of_id IS NULL")
        if restaurant:
            where.append("restaurant = ?")
            params.append(restaurant)
        if max_price is not None:
            where.append("price_kzt <= ?")
            params.append(int(max_price))
        if min_price is not None:
            where.append("price_kzt >= ?")
            params.append(int(min_price))
        if spicy is False:
            where.append("is_spicy_effective = 0")
        elif spicy is True:
            where.append("is_spicy_effective = 1")
        if vegetarian_only:
            where.append("is_vegetarian_candidate = 1")
        if kids_only:
            where.append("is_kids_menu = 1")
        if dish_types:
            ph = ",".join("?" for _ in dish_types)
            where.append(f"dish_type IN ({ph})")
            params.extend(dish_types)

        rows = conn.execute(
            f"SELECT * FROM menu_items WHERE {' AND '.join(where)};",
            params,
        ).fetchall()

        # Фильтр по белкам и аллергенам/исключениям
        filtered: list[Any] = []
        excluded_due_to_allergens: list[str] = []
        for r in rows:
            ok, hit_list = _passes_exclusions(r, exclusions)
            if not ok:
                excluded_due_to_allergens.append(f"{r['id']}:{','.join(hit_list)}")
                continue
            if proteins:
                p_tags = set(json.loads(r["protein_tags_json"]))
                if not any(norm_text(p) in p_tags for p in proteins):
                    continue
            filtered.append(r)

        # FTS5 ранжирование
        expanded = expand_query_tokens(query, db_path) if query.strip() else []
        fts_ranks: dict[str, int] = {}
        if expanded:
            fts_q = _build_fts_query(expanded)
            if fts_q:
                try:
                    fts_rows = conn.execute(
                        "SELECT id, bm25(menu_items_fts) AS rank FROM menu_items_fts WHERE menu_items_fts MATCH ? ORDER BY rank LIMIT 150;",
                        (fts_q,),
                    ).fetchall()
                    fts_ranks = {fr["id"]: idx + 1 for idx, fr in enumerate(fts_rows)}
                except Exception:
                    fts_ranks = {}

        # Специальный честный кейс: «горячий чай» (например в AFSONA его нет — только айс-ти!)
        if hot_tea_q:
            hot_tea_rows = [r for r in filtered if _is_hot_tea_item(row_to_dish_dict(r))]
            if restaurant and not hot_tea_rows:
                # Холодные альтернативы в этом же ресторане (айс-ти, компот, морс, айран)
                cold_alts = [
                    row_to_dish_dict(r)
                    for r in filtered
                    if r["dish_type"] == "drink"
                    and any(k in norm_text(r["name"]) for k in ("аис ти", "компот", "морс", "аиран", "лимонад"))
                ][:4]
                if auto_log_unmatched and session_id:
                    log_unmatched_query(
                        session_id, query, "dish_not_found", restaurant,
                        [a["name"] for a in cold_alts], db_path=db_path,
                    )
                # Показываем также, где горячий чай реально есть (Traveler's Coffee)
                tea_elsewhere = conn.execute(
                    "SELECT * FROM menu_items WHERE restaurant = ? AND category IN ('Авторский чай', 'Спешл меню') AND volume_ml = 800 LIMIT 4;",
                    ("Traveler's Coffee",),
                ).fetchall()
                return {
                    "status": "hot_tea_absent",
                    "exact_match": False,
                    "hot_tea_absent": True,
                    "restaurant": restaurant,
                    "message": (
                        f"В меню «{restaurant}» горячего чая нет (есть только холодные напитки, например айс-ти/компот/айран). "
                        "Горячий авторский чай (800 мл) есть в Traveler's Coffee."
                    ),
                    "items": [],
                    "alternatives": cold_alts,
                    "other_restaurant_matches": [row_to_dish_dict(x) for x in tea_elsewhere],
                    "allergy_disclaimer": (
                        "Внимание: в базе указаны не все ингредиенты соусов и специй — при аллергии мы не можем гарантировать отсутствие следов аллергенов, оператор уточнит на кухне."
                        if exclusions else ""
                    ),
                }
            if hot_tea_rows:
                return {
                    "status": "ok",
                    "exact_match": True,
                    "hot_tea_absent": False,
                    "items": [row_to_dish_dict(r) for r in hot_tea_rows[:limit]],
                    "alternatives": [],
                    "other_restaurant_matches": [],
                    "allergy_disclaimer": (
                        "Состав соусов/сиропов в базе неполный — при аллергии оператор уточнит на кухне."
                        if exclusions else ""
                    ),
                }

        # Обычное ранжирование RRF
        ranked = _rank_candidates_rrf(filtered, query, expanded, fts_ranks)

        # Если искали с strict_no_spicy — поднимаем блюда без перчика рядом и без пометки «пикантный»
        if strict_no_spicy and spicy is False:
            ranked.sort(
                key=lambda x: (
                    x[0]["contains_pepper_on_side"],
                    x[0]["is_piquant_note"],
                    -x[1],
                    x[0]["price_kzt"],
                )
            )

        if not query.strip():
            # Сортировка для запросов по фильтрам (например, "покажи детское меню" или "все супы")
            items = [row_to_dish_dict(r) for r, _, _ in ranked[:limit]]
            return {
                "status": "ok" if items else "not_found",
                "exact_match": bool(items),
                "hot_tea_absent": False,
                "items": items,
                "alternatives": [],
                "other_restaurant_matches": [],
                "excluded_by_allergen_count": len(excluded_due_to_allergens),
                "allergy_disclaimer": (
                    "Важно: описание на сайте не является полным составом (соусы и специи часто не расписаны). "
                    "Отсутствие ингредиента в описании не гарантирует его отсутствие в блюде — при аллергии оператор уточнит на кухне."
                    if exclusions else ""
                ),
            }

        # Проверяем, действительно ли нашлись нужные якорные слова в выбранном ресторане
        top_rows = [r for r, _, _ in ranked[:limit]]
        missing_in_result = _missing_anchor_terms(query, top_rows)

        # Если указан ресторан, но в нём нет нужного блюда/ингредиента — ищем во ВСЕЙ группе MK Family
        if restaurant and (not top_rows or missing_in_result):
            global_res = hybrid_search(
                query=query,
                restaurant=None,
                max_price=max_price,
                spicy=spicy,
                strict_no_spicy=strict_no_spicy,
                exclude_allergens=exclusions,
                vegetarian_only=vegetarian_only,
                kids_only=kids_only,
                limit=limit,
                auto_log_unmatched=False,
                db_path=db_path,
            )
            alts_same_rest = [row_to_dish_dict(r) for r, _, _ in ranked[:3]]
            if auto_log_unmatched and session_id:
                log_unmatched_query(
                    session_id,
                    query,
                    "wrong_restaurant",
                    restaurant,
                    [i["name"] for i in (global_res.get("items", []) + global_res.get("alternatives", []))[:3]],
                    db_path=db_path,
                )
            # Если нужного блюда нет даже по всей сети (напр., пицца с ананасами)
            if global_res["status"] != "ok":
                return {
                    "status": "wrong_restaurant_and_not_found",
                    "exact_match": False,
                    "restaurant_lacks_dish": True,
                    "hot_tea_absent": False,
                    "restaurant": restaurant,
                    "missing_terms": global_res.get("missing_terms") or missing_in_result,
                    "message": (
                        f"В «{restaurant}» такого блюда нет, и во всей сети MK Family точного совпадения по "
                        f"«{query}» нет (отсутствуют позиции с: {', '.join(global_res.get('missing_terms') or missing_in_result)})."
                    ),
                    "items": [],
                    "alternatives": global_res.get("alternatives", [])[:limit],
                    "same_restaurant_examples": alts_same_rest,
                    "allergy_disclaimer": (
                        "Описание блюд неполное — при аллергии оператор уточнит на кухне."
                        if exclusions else ""
                    ),
                }
            return {
                "status": "wrong_restaurant",
                "exact_match": False,
                "restaurant_lacks_dish": True,
                "hot_tea_absent": False,
                "restaurant": restaurant,
                "missing_terms": missing_in_result,
                "message": (
                    f"В «{restaurant}» позиции «{query}» нет, но похожие блюда есть в других ресторанах MK Family."
                ),
                "items": [],
                "alternatives": global_res["items"][:limit],
                "same_restaurant_examples": alts_same_rest,
                "allergy_disclaimer": (
                    "Описание блюд неполное — при аллергии оператор уточнит на кухне."
                    if exclusions else ""
                ),
            }

        # Если искали по всей сети, но отсутствуют ключевые ингредиенты (напр., "пицца с ананасами")
        if missing_in_result:
            # Отбираем ближайшие честные альтернативы по оставшимся словам (напр. просто "пицца")
            non_missing_q = " ".join(
                t for t in content_tokens(query)
                if not any(m in t for m in missing_in_result)
            )
            alt_rows: list[Any] = []
            if non_missing_q:
                alt_ranked = _rank_candidates_rrf(
                    filtered, non_missing_q, expand_query_tokens(non_missing_q, db_path), {}
                )
                alt_rows = [r for r, _, _ in alt_ranked[:limit]]
            else:
                alt_rows = top_rows[:limit]

            alt_dicts = [row_to_dish_dict(r) for r in alt_rows]
            if auto_log_unmatched and session_id:
                log_unmatched_query(
                    session_id,
                    query,
                    "dish_not_found",
                    restaurant,
                    [a["name"] for a in alt_dicts[:3]],
                    db_path=db_path,
                )
            return {
                "status": "not_found_exact",
                "exact_match": False,
                "restaurant_lacks_dish": False,
                "hot_tea_absent": False,
                "missing_terms": missing_in_result,
                "message": (
                    f"Точного совпадения для «{query}» в меню MK Family нет "
                    f"(не найдено сочетание с: {', '.join(missing_in_result)}). Вот ближайшие реальные варианты."
                ),
                "items": [],
                "alternatives": alt_dicts,
                "allergy_disclaimer": (
                    "Описание блюд неполное — при аллергии оператор уточнит на кухне."
                    if exclusions else ""
                ),
            }

        items = [row_to_dish_dict(r) for r in top_rows]
        if not items and auto_log_unmatched and session_id:
            log_unmatched_query(session_id, query, "dish_not_found", restaurant, [], db_path=db_path)

        return {
            "status": "ok" if items else "not_found",
            "exact_match": bool(items),
            "restaurant_lacks_dish": False,
            "hot_tea_absent": False,
            "items": items,
            "alternatives": [],
            "excluded_by_allergen_count": len(excluded_due_to_allergens),
            "allergy_disclaimer": (
                "Важно: описание на сайте называет главные ингредиенты, но не все соусы и специи. "
                "Отсутствие ингредиента в описании не гарантирует его отсутствие в блюде — при аллергии вопрос передаётся оператору."
                if exclusions else ""
            ),
        }
    finally:
        conn.close()


def check_dish_safety(
    dish_id_or_name: str,
    allergies: list[str] | None = None,
    exclusions: list[str] | None = None,
    strict_no_spicy: bool = False,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Бонус №2: честная проверка аллергенов, остроты (с перчиком рядом!) и расхождений описания."""
    dish = get_dish_by_id(dish_id_or_name, db_path)
    if not dish:
        res = hybrid_search(dish_id_or_name, limit=1, auto_log_unmatched=False, db_path=db_path)
        dish = res["items"][0] if res["items"] else None
    if not dish:
        return {"found": False, "reason": f"Блюдо «{dish_id_or_name}» не найдено в базе."}

    all_checks = list({*(norm_text(x) for x in (allergies or [])), *(norm_text(x) for x in (exclusions or []))})
    explicit_hits: list[str] = []
    allergens_set = set(dish["allergen_mentions"])
    for c in all_checks:
        if not c:
            continue
        if c in ("орех", "орехи"):
            if "орехи" in allergens_set or "арахис" in allergens_set:
                explicit_hits.append("орехи/арахис")
        elif c == "лук" and dish["onion_mentioned"]:
            explicit_hits.append("лук")
        elif c == "чеснок" and dish["garlic_mentioned"]:
            explicit_hits.append("чеснок")
        elif c == "молочное" and dish["dairy_mentioned"]:
            explicit_hits.append("молочное")
        elif c in allergens_set:
            explicit_hits.append(c)

    spiciness_warnings: list[str] = []
    if dish["is_spicy_effective"]:
        if dish["spicy_in_text_conflict"]:
            spiciness_warnings.append(
                "В базе отмечено «неострое», но в описании упоминается острый/спайси соус или перец!"
            )
        else:
            spiciness_warnings.append(f"Блюдо острое ({dish['spiciness_note'] or 'по разметке меню'}).")
    else:
        if dish["contains_pepper_on_side"]:
            spiciness_warnings.append(
                "Само блюдо неострое, но подаётся с острым перчиком — можно попросить убрать в комментарии."
            )
        if dish["is_piquant_note"]:
            spiciness_warnings.append("В описании указан пикантный вкус / лёгкая остринка.")

    if explicit_hits:
        safety_status = "unsafe_explicit"
        summary = f"НЕ рекомендуется: в описании/составе явно упомянуты: {', '.join(explicit_hits)}."
    elif allergies:
        safety_status = "uncertain_needs_operator"
        summary = (
            "В описании сайта эти аллергены не указаны, но полный состав соусов и специй в базе отсутствует. "
            "Мы НЕ можем гарантировать безопасность — обязательно передадим вопрос оператору на кухню."
        )
    elif strict_no_spicy and (dish["is_spicy_effective"] or dish["contains_pepper_on_side"] or dish["is_piquant_note"]):
        safety_status = "spicy_caution"
        summary = " ".join(spiciness_warnings)
    else:
        safety_status = "ok_with_note"
        summary = "Явных конфликтов по описанию не найдено (полный состав соусов/специй кухня отдельно не подтверждала)."

    return {
        "found": True,
        "dish_id": dish["id"],
        "restaurant": dish["restaurant"],
        "name": dish["name"],
        "portion": dish["portion"],
        "price_kzt": dish["price_kzt"],
        "safety_status": safety_status,
        "explicit_hits": explicit_hits,
        "allergen_mentions": dish["allergen_mentions"],
        "onion_mentioned": dish["onion_mentioned"],
        "garlic_mentioned": dish["garlic_mentioned"],
        "dairy_mentioned": dish["dairy_mentioned"],
        "spiciness": dish["spiciness"],
        "spiciness_note": dish["spiciness_note"],
        "spiciness_warnings": spiciness_warnings,
        "data_warning": dish["data_warning"],
        "can_guarantee": False if allergies else None,
        "needs_operator_verification": bool(allergies or dish["data_warning"] or dish["spicy_in_text_conflict"]),
        "summary": summary,
    }


def recommend_restaurants(
    query_text: str = "",
    spicy: bool | None = None,
    kids: bool = False,
    vegetarian: bool = False,
    max_price: int | None = None,
    fulfillment_type: str = "delivery",
    now_override: str | None = None,
    top_k: int = 2,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Подбирает 1–2 наиболее подходящих ресторана с коротким честным объяснением."""
    q_norm = norm_text(query_text)
    mentioned = detect_restaurant_mention(query_text)
    all_rests = get_all_restaurants_with_branches(db_path)
    syn_map = _load_synonyms_map(db_path)

    cuisine_boost: dict[str, float] = {}
    for term, targets in syn_map.items():
        if term in q_norm:
            for canonical, kind in targets:
                if kind == "cuisine":
                    cuisine_boost[canonical] = cuisine_boost.get(canonical, 0.0) + 3.0

    # Сигналы из текста
    if kids:
        cuisine_boost["Afsona Family"] = cuisine_boost.get("Afsona Family", 0.0) + 4.0
        cuisine_boost["AFSONA"] = cuisine_boost.get("AFSONA", 0.0) + 2.0
    if any(k in q_norm for k in ("завтрак", "круассан", "торт", "выпечк", "пекарн", "десерт", "пахлав")):
        cuisine_boost["NAN Cakes&Bakes"] = cuisine_boost.get("NAN Cakes&Bakes", 0.0) + 4.0
    if any(k in q_norm for k in ("кофе", "латте", "капучино", "раф", "чаи", "чай")):
        cuisine_boost["Traveler's Coffee"] = cuisine_boost.get("Traveler's Coffee", 0.0) + 4.5
    if any(k in q_norm for k in ("бешбармак", "куырдак", "казах", "кумыс", "шубат", "коже", "осетр")):
        cuisine_boost["Sarqyt"] = cuisine_boost.get("Sarqyt", 0.0) + 4.5
    if any(k in q_norm for k in ("плов", "лагман", "манты", "узбек", "самс")):
        cuisine_boost["AFSONA"] = cuisine_boost.get("AFSONA", 0.0) + 4.0
        cuisine_boost["Afsona Family"] = cuisine_boost.get("Afsona Family", 0.0) + 2.0
    if any(k in q_norm for k in ("донер", "донар", "дурум", "пиде", "кебаб")):
        cuisine_boost["Taksim Fast Food"] = cuisine_boost.get("Taksim Fast Food", 0.0) + 4.0
    if any(k in q_norm for k in ("вок", "рамен", "том ям", "ролл", "суши", "онигири", "кимчи", "азиат", "токпокки")):
        cuisine_boost["Wok Point"] = cuisine_boost.get("Wok Point", 0.0) + 4.5
    if "халал" in q_norm or "шницель" in q_norm:
        cuisine_boost["Friday"] = cuisine_boost.get("Friday", 0.0) + 3.0

    results: list[dict[str, Any]] = []
    for rest in all_rests:
        name = rest["name"]
        score = cuisine_boost.get(name, 0.0)
        if mentioned == name:
            score += 10.0

        s_res = hybrid_search(
            query="" if len(content_tokens(query_text)) == 0 else query_text,
            restaurant=name,
            max_price=max_price,
            spicy=spicy,
            vegetarian_only=vegetarian,
            kids_only=kids,
            limit=3,
            auto_log_unmatched=False,
            db_path=db_path,
        )
        matched_items = s_res.get("items", [])
        if matched_items:
            score += min(3.0, len(matched_items) * 0.9)

        avail = check_availability_and_time(
            restaurant=name,
            fulfillment_type=fulfillment_type,
            now_override=now_override,
            db_path=db_path,
        )
        if avail["open_branches_now"]:
            score += 0.5

        if score <= 0.6 and top_k <= 2:
            # Для совсем размытых запросов делаем популярный нейтральный приоритет
            if name in ("Taksim Fast Food", "AFSONA", "Afsona Family", "Wok Point"):
                score += 0.4

        reason_parts = [rest["cuisine"]]
        if kids and name in ("Afsona Family", "AFSONA", "NAN Cakes&Bakes"):
            reason_parts.append("есть детское меню")
        if vegetarian and matched_items:
            reason_parts.append("есть вегетарианские кандидаты")
        if avail["open_branches_now"]:
            reason_parts.append(f"открыт ({', '.join(b['hours'] for b in avail['branches'] if b['open_now'])})")
        else:
            reason_parts.append(f"сейчас закрыт, ближайшее время: {avail['earliest_valid_label']}")

        results.append(
            {
                "name": name,
                "cuisine": rest["cuisine"],
                "branches": avail["branches"],
                "open_now": bool(avail["open_branches_now"]),
                "positions": rest["positions"],
                "score": round(score, 2),
                "why": "; ".join(reason_parts),
                "sample_dishes": [
                    {
                        "id": i["id"],
                        "name": i["name"],
                        "portion": i["portion"],
                        "price_kzt": i["price_kzt"],
                        "spiciness": i["spiciness"],
                    }
                    for i in matched_items[:2]
                ],
            }
        )

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]
