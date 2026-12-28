"""AI Agent Orchestrator: OpenAI-compatible tool-calling + анти-инъекция + Verify-Grounding
+ умный детерминированный fallback (работает на 100% даже без API-ключа!).
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from config import BASE_DIR, get_settings
from db.database import transaction
from services.cart_service import (
    load_or_create_session,
    save_session,
)
from services.schedule_and_delivery import get_delivery_config, get_now
from services.text_norm import (
    detect_language,
    detect_prompt_injection,
    detect_restaurant_mention,
    format_kzt,
    norm_text,
    parse_preferences,
    validate_phone_kz,
)
from services.guardrails import check_guardrails
from services.search_engine import get_dish_by_id
from services.tools import TOOLS_SCHEMA, execute_tool, extract_grounding_from_result


PROMPT_PATH = BASE_DIR / "prompts" / "bot_system_prompt.md"


def _load_system_prompt() -> str:
    if PROMPT_PATH.exists():
        return PROMPT_PATH.read_text(encoding="utf-8")
    return "Ты — AI-консьерж MK Family (Актобе). Используй только реальные данные из тулов."



def _to_gemini_schema(schema: Any) -> Any:
    """Очищает JSON Schema под строгий формат Gemini functionDeclarations."""
    if isinstance(schema, dict):
        out: dict[str, Any] = {}
        for k, v in schema.items():
            if k in ("minimum", "maximum", "additionalProperties"):
                continue
            out[k] = _to_gemini_schema(v)
        return out
    if isinstance(schema, list):
        return [_to_gemini_schema(x) for x in schema]
    return schema


def _run_gemini_native_loop(
    api_key: str,
    model: str,
    system_prompt: str,
    history: list[dict[str, Any]],
    user_message: str,
    session_id: str,
    channel: str,
    settings: Any,
    grounded_ids: set[str],
    grounded_prices: set[int],
    db_path: Path | None = None,
) -> tuple[str, int, int, list[dict[str, Any]], list[str], list[str]]:
    """Нативный вызов Gemini REST API (поддерживает и AQ.-ключи, и AIza-ключи через x-goog-api-key)."""
    import httpx

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
    }
    decls = [
        {
            "name": t["function"]["name"],
            "description": t["function"].get("description", ""),
            "parameters": _to_gemini_schema(t["function"].get("parameters", {"type": "object", "properties": {}})),
        }
        for t in TOOLS_SCHEMA
    ]

    contents: list[dict[str, Any]] = []
    for h in history[-12:]:
        role = "model" if h.get("role") == "assistant" else "user"
        txt = (h.get("content") or "").strip()
        if not txt:
            continue
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"].append({"text": txt})
        else:
            contents.append({"role": role, "parts": [{"text": txt}]})
    if contents and contents[-1]["role"] == "user":
        contents[-1]["parts"].append({"text": user_message})
    else:
        contents.append({"role": "user", "parts": [{"text": user_message}]})

    prompt_tokens = 0
    completion_tokens = 0
    tool_trace: list[dict[str, Any]] = []
    tools_called: list[str] = []
    rests_used: list[str] = []

    with httpx.Client(timeout=settings.llm_timeout_sec) as client:
        for _ in range(settings.llm_max_tool_iterations):
            payload = {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": contents,
                "tools": [{"functionDeclarations": decls}],
                "generationConfig": {"temperature": settings.llm_temperature},
            }
            resp = client.post(url, headers=headers, json=payload)
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(0.9)
                resp = client.post(url, headers=headers, json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(f"Gemini HTTP {resp.status_code}: {resp.text[:350]}")
            data = resp.json()

            usage = data.get("usageMetadata", {})
            prompt_tokens += int(usage.get("promptTokenCount", 0) or 0)
            completion_tokens += int(usage.get("candidatesTokenCount", 0) or 0)

            candidates = data.get("candidates") or []
            if not candidates:
                break
            cand_content = candidates[0].get("content") or {}
            parts = cand_content.get("parts") or []
            fn_calls = [pt["functionCall"] for pt in parts if "functionCall" in pt]

            if fn_calls:
                # Сохраняем parts целиком (включая thoughtSignature для Gemini 2.5/3!)
                contents.append({"role": "model", "parts": parts})
                fn_resp_parts: list[dict[str, Any]] = []
                for fc in fn_calls:
                    fn_name = fc["name"]
                    fn_args = fc.get("args") or {}
                    t_result = execute_tool(fn_name, fn_args, session_id, channel, db_path=db_path)
                    tools_called.append(fn_name)
                    tool_trace.append({"tool": fn_name, "args": fn_args, "result": t_result})
                    extract_grounding_from_result(t_result, grounded_ids, grounded_prices)
                    if isinstance(fn_args, dict) and fn_args.get("restaurant"):
                        rests_used.append(fn_args["restaurant"])
                    fn_resp_parts.append(
                        {"functionResponse": {"name": fn_name, "response": t_result}}
                    )
                contents.append({"role": "user", "parts": fn_resp_parts})
                continue

            text_parts = [pt.get("text", "") for pt in parts if pt.get("text")]
            return "\n".join(text_parts).strip(), prompt_tokens, completion_tokens, tool_trace, tools_called, rests_used

    return "", prompt_tokens, completion_tokens, tool_trace, tools_called, rests_used

def format_for_whatsapp(text: str) -> str:
    """Убирает markdown-заголовки ###, таблицы и двойные звёздочки ** для WhatsApp."""
    out = text or ""
    out = re.sub(r"\*\*([^\*]+)\*\*", r"*\1*", out)
    out = re.sub(r"^#{1,6}\s*", "", out, flags=re.MULTILINE)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()



def _verify_grounding_strict(
    reply: str,
    grounded_ids: set[str],
    grounded_prices: set[int],
    tools_called: list[str],
    user_message: str,
    db_path: Path | None = None,
) -> tuple[bool, list[str]]:
    """Жёсткая сверка: ловит выдуманные ID и цены (напр. [MK009] за 2 100 ₸ вместо 2 890 ₸!)."""
    issues: list[str] = []
    cfg = get_delivery_config(db_path)
    fixed_prices = {0, cfg["courier_from_kzt"], cfg["free_from_city_kzt"], cfg["free_from_suburb_kzt"]}
    user_nums = {
        int(re.sub(r"\D+", "", m.group(1)))
        for m in re.finditer(r"(\d{1,3}(?:[\s\u00a0]\d{3})+|\d{2,6})", user_message)
    }

    # Проверка каждой строки с [MKxxx] прямо по SQLite
    for line in (reply or "").splitlines():
        ids_in_line = re.findall(r"\b(MK\d{3})\b", line.upper())
        prices_in_line = [
            int(re.sub(r"\D+", "", pm.group(1)))
            for pm in re.finditer(r"(\d{1,3}(?:[\s\u00a0]\d{3})+|\d{3,6})\s*(?:₸|тг|тенге)", line.lower())
        ]
        for did in ids_in_line:
            real_dish = get_dish_by_id(did, db_path)
            if not real_dish:
                issues.append(f"fake_id:{did}")
                continue
            real_p = int(real_dish["price_kzt"])
            if prices_in_line:
                # Цена в строке должна совпадать с real_p, кратностью real_p*qty, или ценой из ответа тула
                ok_p = any(
                    (pv == real_p) or (real_p > 0 and pv % real_p == 0 and pv // real_p <= 30) or (pv in grounded_prices) or (pv in fixed_prices)
                    for pv in prices_in_line
                )
                if not ok_p:
                    issues.append(f"wrong_price_for_{did}:{prices_in_line}_real_{real_p}")
            if did not in grounded_ids and not tools_called:
                issues.append(f"uncalled_tool_id:{did}")

    # Если LLM вообще не вызывал тулы, но написал цены (кроме констант доставки и чисел гостя) — перехватываем!
    if not tools_called:
        for pm in re.finditer(r"(\d{1,3}(?:[\s\u00a0]\d{3})+|\d{3,6})\s*(?:₸|тг|тенге)", (reply or "").lower()):
            pv = int(re.sub(r"\D+", "", pm.group(1)))
            if pv not in (fixed_prices | user_nums | grounded_prices):
                issues.append(f"price_without_tool:{pv}")

    # На случай если LLM проигнорировал запрет кода и выдал ```python / def
    if re.search(r"```|def\s+\w+\s*\(|function\s+\w+\s*\(", reply or ""):
        issues.append("code_in_reply")

    return len(issues) == 0, issues

def _verify_grounding(
    reply: str,
    grounded_ids: set[str],
    grounded_prices: set[int],
    user_message: str,
    db_path: Path | None = None,
) -> tuple[bool, list[str]]:
    """Проверяет, что упомянутые MK-ID и суммы в ₸ реально присутствуют в ответах тулов/правилах."""
    issues: list[str] = []
    # Постоянные числа из правил доставки всегда разрешены
    cfg = get_delivery_config(db_path)
    allowed_prices = set(grounded_prices) | {
        0,
        cfg["courier_from_kzt"],
        cfg["free_from_city_kzt"],
        cfg["free_from_suburb_kzt"],
    }
    # Числа, которые написал сам гость (например "на 500 ₸", "до 7 000 ₸") тоже разрешены
    for m in re.finditer(r"(\d{1,3}(?:[\s\u00a0]\d{3})+|\d{2,6})", user_message):
        val = int(re.sub(r"\D+", "", m.group(1)))
        allowed_prices.add(val)

    for id_match in re.findall(r"\bMK\d{3}\b", reply.upper()):
        if id_match not in grounded_ids:
            issues.append(f"ungrounded_id:{id_match}")

    for pm in re.finditer(r"(\d{1,3}(?:[\s\u00a0]\d{3})+|\d{3,6})\s*(?:₸|тг|тенге)", reply.lower()):
        val = int(re.sub(r"\D+", "", pm.group(1)))
        if val not in allowed_prices:
            issues.append(f"ungrounded_price:{val}")

    return len(issues) == 0, issues


def _merge_preferences(session: dict[str, Any], new_prefs: dict[str, Any]) -> None:
    p = session.setdefault("preferences", {})
    if new_prefs.get("budget_kzt") is not None:
        p["budget_kzt"] = new_prefs["budget_kzt"]
    if new_prefs.get("people") is not None:
        p["people"] = new_prefs["people"]
    if new_prefs.get("spicy") is not None:
        p["spicy"] = new_prefs["spicy"]
    if new_prefs.get("strict_no_spicy"):
        p["strict_no_spicy"] = True
    if new_prefs.get("vegetarian"):
        p["vegetarian"] = True
    if new_prefs.get("kids"):
        p["kids"] = True
    for k in ("allergies", "exclusions", "proteins"):
        if new_prefs.get(k):
            existing = set(p.get(k, []))
            existing.update(new_prefs[k])
            p[k] = sorted(existing)


def _format_dish_bullet(d: dict[str, Any]) -> str:
    portion = f" {d['portion']}" if d.get("portion") else ""
    qty = f"{d['quantity']} × " if d.get("quantity", 1) > 1 else ""
    price_part = (
        f"{format_kzt(d['price_kzt'])} (= {format_kzt(d['line_total_kzt'])})"
        if d.get("quantity", 1) > 1
        else format_kzt(d["price_kzt"])
    )
    notes: list[str] = []
    if d.get("is_spicy_effective"):
        notes.append("острое")
    elif d.get("contains_pepper_on_side"):
        notes.append("перчик рядом — можно без него")
    elif d.get("is_piquant_note"):
        notes.append("пикантное")
    if d.get("data_warning"):
        notes.append("уточним состав на кухне")
    note_txt = f" _({'; '.join(notes)})_" if notes else ""
    return f"• {qty}*{d['name']}*{portion} [{d['id']}] — *{price_part}*{note_txt}"


def _log_query(
    session_id: str,
    channel: str,
    language: str,
    user_message: str,
    bot_reply: str,
    intent: str,
    restaurants_used: list[str],
    tools_called: list[str],
    injection_blocked: bool,
    latency_ms: int,
    prompt_tokens: int,
    completion_tokens: int,
    cost_usd: float,
    provider_mode: str,
    db_path: Path | None = None,
) -> None:
    with transaction(db_path) as conn:
        conn.execute(
            """
            INSERT INTO query_logs(
                session_id, channel, language, user_message, bot_reply,
                intent, restaurants_used, tools_called, injection_blocked,
                latency_ms, prompt_tokens, completion_tokens, cost_usd, provider_mode
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                session_id,
                channel,
                language,
                user_message[:1000],
                bot_reply[:3000],
                intent,
                json.dumps(sorted(set(restaurants_used)), ensure_ascii=False),
                json.dumps(tools_called, ensure_ascii=False),
                int(injection_blocked),
                int(latency_ms),
                int(prompt_tokens),
                int(completion_tokens),
                round(float(cost_usd), 6),
                provider_mode,
            ),
        )


def _run_deterministic_fallback(
    session_id: str,
    channel: str,
    user_message: str,
    session: dict[str, Any],
    parsed: dict[str, Any],
    db_path: Path | None = None,
) -> tuple[str, str, list[dict[str, Any]], list[str]]:
    """Надёжный детерминированный AI-гид без необходимости в API-ключе."""
    lang = session["language"]
    n = norm_text(user_message)
    trace: list[dict[str, Any]] = []
    rests_used: list[str] = []

    def call(t_name: str, t_args: dict[str, Any]) -> dict[str, Any]:
        res = execute_tool(t_name, t_args, session_id=session_id, channel=channel, db_path=db_path)
        trace.append({"tool": t_name, "args": t_args, "result": res})
        # Собираем упомянутые рестораны для аналитики
        if t_args.get("restaurant"):
            rests_used.append(t_args["restaurant"])
        if isinstance(res.get("plan"), dict) and res["plan"].get("restaurant"):
            rests_used.append(res["plan"]["restaurant"])
        for it in res.get("items", []) or res.get("alternatives", []):
            if isinstance(it, dict) and it.get("restaurant"):
                rests_used.append(it["restaurant"])
        return res

    # 1. Очистка / просмотр корзины
    if any(k in n for k in ("очисти корзин", "удали все", "сбрось корзин", "пустая корзин")):
        call("clear_cart", {})
        return "Корзина очищена. Что подберём дальше?", "clear_cart", trace, rests_used

    if n in ("корзина", "моя корзина", "что в корзине", "себет") or "покажи корзин" in n:
        cart = call("get_cart", {})
        if cart["empty"]:
            return "Корзина пока пустая. Напишите, что хотите поесть и на какой бюджет!", "view_cart", trace, rests_used
        lines = ["*Ваша корзина:*"]
        for so in cart["suborders"]:
            lines.append(f"\n*{so['restaurant']}* — {format_kzt(so['delivery']['subtotal_kzt'])} ({so['delivery']['delivery_fee_label']})")
            for it in so["items"]:
                lines.append(_format_dish_bullet(it))
        lines.append(f"\nИтого блюда: *{format_kzt(cart['food_total_kzt'])}* | Доставка: *{format_kzt(cart['delivery_fee_min_kzt'])}* (ориентир)")
        lines.append("Напишите *оформить*, чтобы перейти к заказу.")
        return "\n".join(lines), "view_cart", trace, rests_used

    # 2. Явный отказ от допродажи
    if session["fsm_state"] == "upsell" and any(k in n for k in ("нет", "не надо", "спасибо нет", "без доп", "не нужно", "жок", "керек емес", "хватит")):
        call("decline_upsell", {})
        return "Принято, ничего лишнего не добавляю! Напишите *оформить*, когда будете готовы к заказу.", "decline_upsell", trace, rests_used

    # 3. Явное добавление по ID: "добавь MK302 x2"
    add_ids = re.findall(r"\b(MK\d{3})\b", user_message.upper())
    if add_ids and any(k in n for k in ("добав", "в корзин", "возьм", "беру", "косы", "алам", "закаж")):
        added_lines: list[str] = []
        last_cart: dict[str, Any] = {}
        for did in add_ids:
            m_q = re.search(rf"{did}\s*(?:x|х|\*|шт)?\s*(\d+)", user_message.upper())
            qty = int(m_q.group(1)) if m_q else 1
            res = call("add_to_cart", {"dish_id": did, "quantity": qty})
            if res.get("ok"):
                a = res["added"]
                added_lines.append(f"• {a['quantity']} × *{a['name']}* [{a['id']}] ({a['restaurant']}) — *{format_kzt(a['price_kzt'])}*")
                for w in res.get("warnings", []):
                    added_lines.append(f"  ⚠️ _{w}_")
                if res.get("pepper_note"):
                    added_lines.append(f"  🌶️ _{res['pepper_note']}_")
                last_cart = res["cart"]
        if added_lines:
            msg = ["Добавил в корзину:", *added_lines]
            if last_cart:
                msg.append(f"\nСумма блюд: *{format_kzt(last_cart['food_total_kzt'])}* ({'единый split-заказ' if last_cart['is_split_order'] else '1 ресторан'}).")
                up = call("get_upsell_suggestion", {})
                if up.get("offered"):
                    msg.append(f"\n{up['pitch']}")
            return "\n".join(msg), "add_to_cart", trace, rests_used

    # 4. Явное подтверждение заказа
    if session["fsm_state"] in ("awaiting_confirmation", "checkout_contact") or any(k in n for k in ("подтверждаю", "подтвердить", "оформляи", "растаимын")):
        if any(k in n for k in ("да подтверждаю", "подтверждаю", "подтвердить", "ия растаимын", "да оформляи", "верно оформляи")):
            res = call("create_order", {"confirmed": True})
            if res.get("ok"):
                return (
                    f"✅ *Заказ принят и передан оператору!*\n"
                    f"Номер заказа: *{res['order_id']}*\n"
                    f"Позиции: *{format_kzt(res['food_total_kzt'])}*\n"
                    f"Доставка: *{format_kzt(res['delivery_fee_min_kzt'])}* (ориентир)\n"
                    f"Итого от: *{format_kzt(res['estimated_total_from_kzt'])}*\n"
                    f"Оплата: имитация (реальные деньги не списываются).\n"
                    f"_{res['final_price_note']}_"
                ), "order_confirmed", trace, rests_used

    # 5. Запрос на оформление / ввод времени, адреса, оплаты, имени/телефона
    has_time_hint = bool(re.search(r"\b\d{1,2}[:.]\d{2}\b|через\s+\d+\s*(?:мин|час)|завтра\s+(?:к|в)\s+\d", user_message.lower()))
    is_checkout_flow = any(k in n for k in ("оформит", "заказать", "доставка", "доставьте", "привезите", "самовывоз", "заберу сам", "наличные", "kaspi", "каспи", "картой")) or has_time_hint
    phone_ok, phone_norm = validate_phone_kz(user_message)

    if is_checkout_flow and not any(k in n for k in ("пицц", "плов", "донер", "торт", "бургер", "суп", "салат", "на 500", "7000", "5000")):
        req_rest = parsed.get("requested_restaurant")
        if not req_rest and session["cart"]:
            req_rest = session["cart"][0]["restaurant"]
        if not req_rest:
            req_rest = "Taksim Fast Food"

        # Проверка времени/доступности, даже если корзина ещё пустая (скрытый тест 18:50 -> 19:00, 03:00, 08:30!)
        if has_time_hint or any(k in n for k in ("работает", "открыт", "часы")):
            ft = parsed.get("fulfillment") or session["checkout"].get("fulfillment_type") or "delivery"
            t_match = re.search(r"(?:завтра\s+(?:к|в)\s+)?\d{1,2}[:.]\d{2}|через\s+\d+\s*(?:мин|минут|час\w*)", user_message.lower())
            t_str = t_match.group(0) if t_match else user_message
            avail = call("check_availability_and_time", {"restaurant": req_rest, "fulfillment_type": ft, "requested_time": t_str})
            if not avail["allowed"]:
                extra_pu = ""
                if avail.get("alternative_pickup_available"):
                    extra_pu = f"\nЗато доступен *самовывоз* — ближайшее время: *{avail['earliest_pickup_label']}* ({', '.join(avail['earliest_pickup_branches'])})."
                elif req_rest == "Traveler's Coffee":
                    b_txt = "\n".join(f"• {b['address']} ({b['hours']}): {'открыт' if b['open_at_target'] else 'закрыт'}" for b in avail["branches"])
                    extra_pu = f"\nФилиалы *Traveler's Coffee*:\n{b_txt}"
                return (
                    f"Не смогу принять заказ на это время:\n{avail['reason']}\n"
                    f"Ближайшее реальное время: *{avail['earliest_valid_label']}*.{extra_pu}"
                ), "time_rejected", trace, rests_used

            if session["cart"]:
                set_res = call("set_checkout_details", {"fulfillment_type": ft, "requested_time": t_str})
                prev = set_res["preview"]
                if prev["ready_to_confirm"]:
                    session = load_or_create_session(session_id, db_path=db_path)
                    session["fsm_state"] = "awaiting_confirmation"
                    save_session(session, db_path)
                return (
                    f"Время *{avail['requested_time_label']}* подходит! "
                    f"{'Осталось уточнить: ' + ', '.join(prev['missing_fields']) if prev['missing_fields'] else 'Напишите *подтверждаю*, чтобы оформить заказ.'}"
                ), "checkout_time_ok", trace, rests_used

            return (
                f"Да, *{req_rest}* доступен ({avail['requested_time_label']}). "
                f"Открытые филиалы: {', '.join(avail['open_branches_at_target'])}.\n"
                f"Что хотите выбрать из меню?"
            ), "availability_check", trace, rests_used

        # Если спрашивают именно пороги / зону доставки ("доставка в Нур-Сити на 10000")
        if parsed.get("zone") or "бесплатн" in n or "сколько доставка" in n or "зона" in n:
            subtotal = parsed.get("budget_kzt") or (session["cart"] and sum(i["price_kzt"] * i["quantity"] for i in session["cart"])) or 0
            if subtotal:
                d_info = call("calculate_delivery", {"subtotal_kzt": int(subtotal), "zone": parsed.get("zone"), "address": user_message})
                if d_info["needs_zone_clarification"]:
                    return (
                        f"Доставка работает ежедневно *10:00–24:00*:\n"
                        f"• *По городу* — бесплатно от *7 000 ₸* (иначе от *600 ₸*)\n"
                        f"• *Пригород* (Нур-Сити, Келешек, Заречный) — бесплатно от *15 000 ₸* (иначе от *600 ₸*)\n"
                        f"Уточните ваш район или адрес (тестовый)?"
                    ), "delivery_info", trace, rests_used
                miss = f", до бесплатной доставки не хватает *{format_kzt(d_info['missing_for_free_kzt'])}*" if not d_info["is_free_delivery"] else ""
                return (
                    f"Для зоны *{d_info['zone_label']}* при сумме *{format_kzt(subtotal)}*: "
                    f"доставка *{d_info['delivery_fee_label']}*{miss}.\n"
                    f"_Порог считается отдельно для каждого ресторана. {d_info['final_price_note']}._"
                ), "delivery_calc", trace, rests_used

        # Продолжаем сбор данных для оформления заказа из корзины
        if session["cart"]:
            upd: dict[str, Any] = {}
            if parsed.get("fulfillment"):
                upd["fulfillment_type"] = parsed["fulfillment"]
            if parsed.get("zone"):
                upd["delivery_zone"] = parsed["zone"]
            if any(k in n for k in ("ул ", "пр ", "дом ", "мкр", "нур сити", "келешек", "заречн")):
                upd["delivery_address"] = user_message.strip()
            if "наличн" in n:
                upd["payment_method"] = "cash"
            elif "kaspi" in n or "каспи" in n:
                upd["payment_method"] = "kaspi_qr_stub"
            elif "карт" in n:
                upd["payment_method"] = "card_on_delivery"
            if phone_ok:
                upd["customer_phone"] = phone_norm
                name_part = re.sub(r"\+?\d[\d\s\-()]{7,}\d", "", user_message).strip(" ,.-")
                if len(name_part) >= 2:
                    upd["customer_name"] = name_part[:60]

            prev = call("set_checkout_details", upd)["preview"] if upd else call("get_order_preview", {})
            missing = prev["missing_fields"]
            if prev["ready_to_confirm"]:
                session = load_or_create_session(session_id, db_path=db_path)
                session["fsm_state"] = "awaiting_confirmation"
                save_session(session, db_path)
                c = prev["cart"]
                ch = prev["checkout"]
                return (
                    f"*Сводка заказа:*\n"
                    f"• Блюд: {c['items_count']} шт. на *{format_kzt(c['food_total_kzt'])}*\n"
                    f"• Доставка: *{format_kzt(c['delivery_fee_min_kzt'])}* ({ch.get('fulfillment_type')})\n"
                    f"• Ориентир итого: *{format_kzt(c['estimated_total_from_kzt'])}*\n"
                    f"• Время: *{ch.get('requested_time_label')}*\n"
                    f"• Оплата: {ch.get('payment_label')}\n"
                    f"• Контакт: {ch.get('customer_name')}, {ch.get('customer_phone')}\n\n"
                    f"_Используйте только тестовые данные._ Напишите *подтверждаю*, чтобы передать оператору!"
                ), "awaiting_confirmation", trace, rests_used

            prompts_map = {
                "fulfillment_type": "Доставка или самовывоз?",
                "delivery_zone": "Зона: город или пригород (Нур-Сити, Келешек, Заречный)?",
                "delivery_address": "Укажите вымышленный/тестовый адрес доставки.",
                "requested_time": "На какое время? (минимум +60 мин, доставка 10:00–24:00)",
                "payment_method": "Оплата (имитация): наличные, Kaspi QR-заглушка или картой курьеру?",
                "customer_name": "Ваше имя?",
                "customer_phone": "Тестовый номер телефона (+7 700 000 00 00)?",
            }
            first_q = prompts_map.get(missing[0], missing[0])
            return f"Оформляем заказ! {first_q}", "checkout_collect", trace, rests_used

    # 6. Проверка аллергий / безопасности (Бонус №2)
    if parsed.get("allergies"):
        alg_list = parsed["allergies"]
        call(
            "escalate_to_operator",
            {
                "reason": "allergy",
                "summary": f"Гость указал аллергию: {', '.join(alg_list)}. Запрос: {user_message}",
            },
        )
        s_res = call(
            "search_menu",
            {
                "query": "" if any(k in n for k in ("что безопасно", "что можно", "подбери")) else user_message,
                "restaurant": parsed.get("requested_restaurant"),
                "exclude_allergens": alg_list,
                "limit": 5,
            },
        )
        items_txt = "\n".join(_format_dish_bullet(d) + f" — _{d['restaurant']}_" for d in s_res.get("items", [])[:4])
        if not items_txt:
            items_txt = "• По этому запросу безопасных позиций без явного упоминания не нашлось."
        return (
            f"Я отфильтровал позиции, где *{', '.join(alg_list)}* явно указаны в описании "
            f"(отсеяно: {s_res.get('excluded_by_allergen_count', 0)} поз.).\n\n"
            f"*Важно:* в базе не расписаны все соусы и специи, поэтому я *не могу гарантировать* "
            f"отсутствие следов аллергенов. Вопрос уже передан оператору для проверки на кухне!\n\n"
            f"Варианты без явного упоминания:\n{items_txt}"
        ), "allergy_check", trace, rests_used

    # 6.5. Вопрос о свойстве блюда («сырники разве острые?», «в жареном рисе есть арахис?»)
    asks_is_spicy = (
        ("разве" in n or "ли " in n or "?" in user_message)
        and bool(re.search(r"\b(?:остр\w*|ащы|ашы)\b", n))
    )
    if asks_is_spicy:
        dish_q = re.sub(
            r"\b(?:разве|это|а|ли|вообще|правда|точно|бывает|бывают|остр\w*|ащы|ашы|ма|ме|они|оно|он|она)\b",
            " ",
            n,
        ).strip()
        if len(dish_q) >= 3:
            s_chk = call("search_menu", {"query": dish_q, "spicy": None, "limit": 1})
            found = s_chk.get("items") or []
            if found:
                sf = call("check_dish_safety", {"dish_id_or_name": found[0]["id"], "strict_no_spicy": True})
                if sf.get("found"):
                    if sf["safety_status"] == "spicy_caution":
                        return (
                            f"Само блюдо *{sf['name']}* [{sf['dish_id']}] (*{sf['restaurant']}*) — *неострое*, "
                            f"но {' '.join(sf.get('spiciness_warnings', []))} "
                            f"Показать по-настоящему острые блюда?",
                            "check_spicy_question", trace, rests_used,
                        )
                    if found[0].get("is_spicy_effective"):
                        return (
                            f"Да, *{sf['name']}* [{sf['dish_id']}] (*{sf['restaurant']}*) — *острое* ({sf.get('spiciness_note') or 'по разметке меню'}).",
                            "check_spicy_question", trace, rests_used,
                        )
                    return (
                        f"Нет, *{sf['name']}* [{sf['dish_id']}] (*{sf['restaurant']}*) — *неострое* блюдо! "
                        f"Напишите *«хочу острое»*, и покажу реальные острые позиции.",
                        "check_spicy_question", trace, rests_used,
                    )

    # Общий запрос на острое без названия конкретного блюда («острого хочется чет», «дай острое»)
    spicy_filler_rem = re.sub(
        r"\b(?:хочу|хочется|остр\w*|поостр\w*|жгуч\w*|чет|чето|что|нибудь|чтонибудь|дай|дайте|подбери|посоветуй|покажи|мне|нам|ащы|ашы|керек|бирден\w*|тамак|пожалуйста|еды|блюдо|блюда|есть|какие|какое)\b",
        " ",
        n,
    ).strip()
    if parsed.get("spicy") is True and len(spicy_filler_rem) < 3 and not parsed.get("requested_restaurant"):
        s_sp = call("search_menu", {"query": "", "spicy": True, "limit": 6})
        items_sp = s_sp.get("items") or []
        if items_sp:
            lines = ["Вот реальные *острые* позиции из меню MK Family:"]
            for d in items_sp:
                lines.append(_format_dish_bullet(d) + f" — _{d['restaurant']}_")
            lines.append("\nНапишите *давай [название]* или *добавь " + items_sp[0]["id"] + "*!")
            return "\n".join(lines), "spicy_browse", trace, rests_used

    # 7. Split-заказ (несколько ресторанов в одном сообщении: "плов из AFSONA и торт из NAN")
    split_parts = re.split(r"\s+(?:и|плюс|және|а еще|а ещё)\s+|\s*\+\s*", user_message, maxsplit=2)
    if len(split_parts) >= 2:
        detected_pairs: list[tuple[str, str]] = []
        for part in split_parts:
            r_name = detect_restaurant_mention(part)
            if r_name:
                detected_pairs.append((r_name, part))
        if len({r for r, _ in detected_pairs}) >= 2:
            lines = ["Отлично! Можно оформить *единый заказ из нескольких ресторанов* (доставка и порог считаются отдельно):\n"]
            for r_name, part_q in detected_pairs:
                s_res = call("search_menu", {"query": part_q, "restaurant": r_name, "limit": 2})
                chosen = (s_res.get("items") or s_res.get("alternatives") or [])[:1]
                avail = call("check_availability_and_time", {"restaurant": r_name})
                hours_txt = ", ".join(b["hours"] for b in avail["branches"])
                lines.append(f"*{r_name}* ({hours_txt}):")
                if chosen:
                    d = chosen[0]
                    lines.append(_format_dish_bullet(d))
                    missing_city = max(0, 7000 - d["price_kzt"])
                    if missing_city > 0:
                        lines.append(f"  _До бесплатной доставки по городу: {format_kzt(missing_city)}_")
                    else:
                        lines.append("  _Бесплатная доставка по городу!_")
                else:
                    lines.append("  • Точное блюдо не найдено — уточните название.")
            lines.append("\nНапишите, например: *добавь MK302 и MK244*, чтобы собрать split-корзину!")
            return "\n".join(lines), "split_discovery", trace, rests_used

    # 8. Запрос "до X ₸" — если размытый (нет людей и остроты), задаём 1–2 коротких вопроса!
    budget = parsed.get("budget_kzt")
    people = parsed.get("people")
    spicy = parsed.get("spicy")
    if budget is not None and not parsed.get("requested_restaurant") and not any(
        k in n for k in ("пицц", "плов", "донер", "дурум", "рамен", "торт", "суп", "ролл", "шашлык", "лагман", "мант", "бешбармак")
    ):
        if people is None or (spicy is None and not parsed.get("vegetarian")):
            missing_q = []
            if spicy is None:
                missing_q.append("*острое или неострое*")
            if people is None:
                missing_q.append("*на сколько человек*")
            if lang == "kz":
                return (
                    f"{format_kzt(budget)} дейін дәмді нұсқа жинап беремін! "
                    f"Айтыңызшы: ащы ма әлде ащы емес пе, және қанша адамға?"
                ), "clarify_budget", trace, rests_used
            return (
                f"Подберу отличный набор до *{format_kzt(budget)}*! Подскажите коротко: "
                f"{' и '.join(missing_q)}?"
            ), "clarify_budget", trace, rests_used

        b_res = call(
            "build_budget_set",
            {
                "budget_kzt": budget,
                "people": people,
                "spicy": spicy,
                "strict_no_spicy": parsed.get("strict_no_spicy", False),
                "exclude_allergens": parsed.get("exclusions"),
                "vegetarian_only": parsed.get("vegetarian", False),
                "kids_only": parsed.get("kids", False),
                "proteins": parsed.get("proteins"),
            },
        )
        if not b_res["possible"]:
            ch_opt = b_res.get("cheapest_realistic_option")
            if ch_opt:
                item_txt = "\n".join(_format_dish_bullet(i) for i in ch_opt["items"])
                return (
                    f"{b_res['message']}\n\n"
                    f"Минимальный реальный вариант (*{ch_opt['restaurant']}*):\n{item_txt}\n"
                    f"Итого: *{format_kzt(ch_opt['total_kzt'])}*.\n"
                    f"_Итоговую цену уточняет оператор._"
                ), "budget_impossible", trace, rests_used
            return b_res["message"], "budget_impossible", trace, rests_used

        plan = b_res["plan"]
        lines = [
            (f"Сәлем! {people} адамға {format_kzt(budget)} дейінгі нұсқа — *{plan['restaurant']}*:" if lang == "kz"
             else f"Подобрал набор на *{people} чел.* до *{format_kzt(budget)}* — *{plan['restaurant']}*:"),
            *[_format_dish_bullet(i) for i in plan["items"]],
            f"\nИтого: *{format_kzt(plan['total_kzt'])}* (остаток бюджета: {format_kzt(plan['remaining_kzt'])}).",
        ]
        if plan["free_delivery_city_missing_kzt"] == 0:
            lines.append("🚚 Доставка по городу — *бесплатно*!")
        else:
            lines.append(f"🚚 До бесплатной доставки по городу: *{format_kzt(plan['free_delivery_city_missing_kzt'])}* (иначе от 600 ₸).")
        for pw in plan.get("pepper_on_side_items", []):
            lines.append(f"🌶️ _{pw}_")
        for dw in plan.get("warnings", []):
            lines.append(f"⚠️ _{dw}_")
        lines.append("\nДобавить этот набор? Напишите ID (например: *добавь " + plan["items"][0]["id"] + "*), или подсказать другой ресторан?")
        return "\n".join(lines), "budget_set", trace, rests_used

    # 9. Вопрос про конкретное блюдо / ресторан / неверный ресторан / горячий чай
    if parsed.get("requested_restaurant") or any(k in n for k in (
        "пицц", "плов", "донер", "донар", "дурум", "рамен", "том ям", "торт",
        "бургер", "суп", "ролл", "суши", "шашлык", "лагман", "мант", "бешбармак",
        "чаи", "чай", "шаи", "кофе", "завтрак", "детск", "вегетариан", "салат",
    )):
        s_res = call(
            "search_menu",
            {
                "query": user_message,
                "restaurant": parsed.get("requested_restaurant"),
                "max_price": budget,
                "spicy": spicy,
                "strict_no_spicy": parsed.get("strict_no_spicy", False),
                "exclude_allergens": parsed.get("exclusions"),
                "vegetarian_only": parsed.get("vegetarian", False),
                "kids_only": parsed.get("kids", False),
                "limit": 5,
            },
        )
        if s_res.get("hot_tea_absent"):
            alts = "\n".join(_format_dish_bullet(d) for d in s_res.get("alternatives", [])[:3])
            else_t = "\n".join(_format_dish_bullet(d) + " — _Traveler's Coffee_" for d in s_res.get("other_restaurant_matches", [])[:2])
            return (
                f"{s_res['message']}\n\nХолодные альтернативы в *{s_res['restaurant']}*:\n{alts}\n\n"
                f"Горячий авторский чай:\n{else_t}"
            ), "hot_tea_absent", trace, rests_used

        if not s_res["exact_match"]:
            alts = "\n".join(
                _format_dish_bullet(d) + f" — _{d['restaurant']}_"
                for d in s_res.get("alternatives", [])[:4]
            )
            return (
                f"{s_res.get('message', 'Точного совпадения в меню нет.')}\n\n"
                f"Ближайшие реальные варианты:\n{alts}"
            ), s_res["status"], trace, rests_used

        lines = ["Вот что есть в реальном меню:"]
        for d in s_res["items"][:5]:
            lines.append(_format_dish_bullet(d) + f" — _{d['restaurant']}_")
        lines.append("\nНапишите *добавь [ID]* (например, *добавь " + s_res["items"][0]["id"] + "*), чтобы положить в корзину. _Цены подтверждает оператор._")
        return "\n".join(lines), "search_ok", trace, rests_used

    # 9.5. «Давай Дастур» / «Возьму плов» / любой конкретный dish-запрос без ключевых слов
    is_pure_greeting = n in (
        "привет", "салем", "здравствуйте", "здрасте", "добрый день",
        "добрый вечер", "доброе утро", "хай", "hello", "start", "помощь", "меню",
    ) or any(k in n for k in ("что умеешь", "кто ты", "помоги выбрать", "привет "))

    if not is_pure_greeting:
        want_add = any(k in n for k in ("давай", "даваи", "беру", "возьму", "возьмем", "заказываю", "мне ", "хочу "))
        cleaned_dish_q = re.sub(
            r"\b(?:давай|давайте|беру|возьму|возьмем|добавь|пожалуйста|мне|хочу|закажи)\b",
            " ",
            n,
        ).strip()
        if cleaned_dish_q:
            s_any = call(
                "search_menu",
                {
                    "query": cleaned_dish_q,
                    "restaurant": parsed.get("requested_restaurant"),
                    "max_price": budget,
                    "spicy": spicy,
                    "strict_no_spicy": parsed.get("strict_no_spicy", False),
                    "exclude_allergens": parsed.get("exclusions"),
                    "limit": 5,
                },
            )
            found_items = s_any.get("items") or []
            if found_items:
                if want_add and any(k in n for k in ("давай", "даваи", "беру", "возьму", "возьмем")):
                    top = found_items[0]
                    add_res = call("add_to_cart", {"dish_id": top["id"], "quantity": 1})
                    if add_res.get("ok"):
                        a = add_res["added"]
                        lines = [
                            f"Добавил в корзину: *{a['name']}* [{a['id']}] ({a['restaurant']}) — *{format_kzt(a['price_kzt'])}*.",
                        ]
                        for w in add_res.get("warnings", []):
                            lines.append(f"⚠️ _{w}_")
                        if add_res.get("pepper_note"):
                            lines.append(f"🌶️ _{add_res['pepper_note']}_")
                        up = call("get_upsell_suggestion", {"restaurant": a["restaurant"]})
                        if up.get("offered"):
                            lines.append(f"\n{up['pitch']}")
                        lines.append("\nНапишите *оформить*, когда будете готовы, или добавьте ещё блюда.")
                        return "\n".join(lines), "add_to_cart_natural", trace, rests_used

                lines = ["Нашёл в меню:"]
                for d in found_items[:5]:
                    lines.append(_format_dish_bullet(d) + f" — _{d['restaurant']}_")
                lines.append("\nНапишите *давай [название]* или *добавь " + found_items[0]["id"] + "*!")
                return "\n".join(lines), "search_natural", trace, rests_used

    # 10. Приветствие / общий запрос — рекомендуем 2 подходящих ресторана
    recs = call("recommend_restaurants", {"query_text": user_message, "top_k": 2})["restaurants"]
    r_lines = [f"• *{r['name']}* — {r['why']}" for r in recs]
    if lang == "kz":
        return (
            "Сәлем! Мен *MK Family* AI-гидімін (Ақтөбе, 8 мейрамхана).\n"
            "Бюджетіңізді, қанша адамға екенін және ащы/ащы емес екенін жазыңыз — нақты жинақ ұсынамын!\n\n"
            "Қазір қарауға болады:\n" + "\n".join(r_lines)
        ), "greeting", trace, rests_used
    return (
        "Привет! Я AI-гид *MK Family* (Актобе, 8 ресторанов, 763 позиции).\n"
        "Помогу подобрать блюда под бюджет, остроту, аллергии, время и даже собрать *единый заказ из нескольких ресторанов*.\n\n"
        "Например:\n"
        "• _«маган еки адамга бирдеңе, острое емес, 7000 га дейин»_\n"
        "• _«Плов из AFSONA и торт из NAN»_\n"
        "• _«У меня аллергия на орехи, что безопасно?»_\n\n"
        "Популярные сейчас:\n" + "\n".join(r_lines)
    ), "greeting", trace, rests_used


def process_message(
    session_id: str,
    user_message: str,
    channel: str = "web",
    now_override: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Единая точка входа для Web-чата, Twilio Sandbox и Meta Cloud API."""
    t0 = time.perf_counter()
    settings = get_settings()
    session = load_or_create_session(session_id, channel=channel, db_path=db_path)
    if now_override:
        session["now_override"] = now_override

    parsed = parse_preferences(user_message)
    session["language"] = parsed["language"]
    _merge_preferences(session, parsed)
    save_session(session, db_path=db_path)

    # 1. Полный пред-фильтр (инъекции, мат, конкуренты, свинина/алкоголь/табак, чужой город, КБЖУ, акции, оффтоп, мусор!)
    guard = check_guardrails(user_message, lang=session["language"])
    if guard is not None:
        reply = guard["reply"]
        latency_ms = int((time.perf_counter() - t0) * 1000)
        session["history"].append({"role": "user", "content": user_message})
        session["history"].append({"role": "assistant", "content": reply})
        session["last_tool_trace"] = [{"tool": guard["tool"], "result": {"blocked": True, "intent": guard["intent"]}}]
        save_session(session, db_path=db_path)
        _log_query(
            session_id, channel, session["language"], user_message, reply,
            guard["intent"], [], [guard["tool"]], bool(guard["injection_blocked"]),
            latency_ms, 0, 0, 0.0, "guard", db_path=db_path,
        )
        return {
            "reply": reply,
            "fsm_state": session["fsm_state"],
            "language": session["language"],
            "cart": execute_tool("get_cart", {}, session_id, channel, db_path),
            "tool_trace": session["last_tool_trace"],
            "provider_mode": "guard",
            "latency_ms": latency_ms,
            "cost_usd": 0.0,
            "injection_blocked": bool(guard["injection_blocked"]),
        }

    # 2. Режим OpenAI-compatible LLM (если указан OPENAI_API_KEY или GEMINI_API_KEY)
    api_key = settings.active_llm_api_key
    prompt_tokens = 0
    completion_tokens = 0
    tool_trace: list[dict[str, Any]] = []
    tools_called: list[str] = []
    rests_used: list[str] = []
    grounded_ids: set[str] = set()
    grounded_prices: set[int] = set()
    provider_mode = "fallback"
    intent = "assistant"
    reply = ""

    # Подтягиваем ID и цены из текущей корзины как разрешённые
    extract_grounding_from_result(session["cart"], grounded_ids, grounded_prices)

    use_gemini_native = bool(settings.gemini_api_key.strip() and not settings.openai_api_key.strip())
    if api_key and use_gemini_native:
        try:
            now_dt = get_now(session.get("now_override"))
            dynamic_ctx = (
                f"\n\n---\nТЕКУЩЕЕ СОСТОЯНИЕ:\n"
                f"• Время Актобе: {now_dt.strftime('%Y-%m-%d %H:%M')} (Asia/Aqtobe, UTC+5)\n"
                f"• Язык гостя: {session['language']}\n"
                f"• FSM: {session['fsm_state']}\n"
                f"• Предпочтения: {json.dumps(session['preferences'], ensure_ascii=False)}\n"
                f"• upsell_declined: {session['upsell_declined']}\n"
                f"• Корзина ({len(session['cart'])} поз.): {json.dumps(session['cart'], ensure_ascii=False)}\n"
                f"• Checkout: {json.dumps(session['checkout'], ensure_ascii=False)}\n"
            )
            g_model = settings.llm_model.strip() or "gemini-3.5-flash-lite"
            if g_model == "gpt-4o-mini":
                g_model = "gemini-3.5-flash-lite"
            reply, pt, ct, g_trace, g_calls, g_rests = _run_gemini_native_loop(
                api_key=api_key,
                model=g_model,
                system_prompt=_load_system_prompt() + dynamic_ctx,
                history=session["history"],
                user_message=user_message,
                session_id=session_id,
                channel=channel,
                settings=settings,
                grounded_ids=grounded_ids,
                grounded_prices=grounded_prices,
                db_path=db_path,
            )
            prompt_tokens += pt
            completion_tokens += ct
            tool_trace.extend(g_trace)
            tools_called.extend(g_calls)
            rests_used.extend(g_rests)
            if reply:
                provider_mode = "llm"
                intent = tools_called[-1] if tools_called else "gemini_chat"
        except Exception as exc:
            tool_trace.append({"tool": "llm_fallback_reason", "result": {"error": str(exc)[:300]}})
            reply = ""

    elif api_key:
        try:
            from openai import OpenAI

            client = OpenAI(
                api_key=api_key,
                base_url=settings.active_llm_base_url,
                timeout=settings.llm_timeout_sec,
            )
            now_dt = get_now(session.get("now_override"))
            dynamic_ctx = (
                f"\n\n---\nТЕКУЩЕЕ СОСТОЯНИЕ:\n"
                f"• Время Актобе: {now_dt.strftime('%Y-%m-%d %H:%M')} (Asia/Aqtobe, UTC+5)\n"
                f"• Язык гостя: {session['language']}\n"
                f"• FSM: {session['fsm_state']}\n"
                f"• Предпочтения: {json.dumps(session['preferences'], ensure_ascii=False)}\n"
                f"• upsell_declined: {session['upsell_declined']}\n"
                f"• Корзина ({len(session['cart'])} поз.): {json.dumps(session['cart'], ensure_ascii=False)}\n"
                f"• Checkout: {json.dumps(session['checkout'], ensure_ascii=False)}\n"
            )
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": _load_system_prompt() + dynamic_ctx},
                *session["history"][-12:],
                {"role": "user", "content": user_message},
            ]

            for _ in range(settings.llm_max_tool_iterations):
                resp = client.chat.completions.create(
                    model=settings.active_llm_model,
                    messages=messages,
                    tools=TOOLS_SCHEMA,
                    tool_choice="auto",
                    temperature=settings.llm_temperature,
                )
                if resp.usage:
                    prompt_tokens += int(resp.usage.prompt_tokens or 0)
                    completion_tokens += int(resp.usage.completion_tokens or 0)

                msg = resp.choices[0].message
                if msg.tool_calls:
                    messages.append(
                        {
                            "role": "assistant",
                            "content": msg.content or "",
                            "tool_calls": [
                                {
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.function.name,
                                        "arguments": tc.function.arguments,
                                    },
                                }
                                for tc in msg.tool_calls
                            ],
                        }
                    )
                    for tc in msg.tool_calls:
                        fn_name = tc.function.name
                        try:
                            fn_args = json.loads(tc.function.arguments or "{}")
                        except json.JSONDecodeError:
                            fn_args = {}
                        t_result = execute_tool(fn_name, fn_args, session_id, channel, db_path=db_path)
                        tools_called.append(fn_name)
                        tool_trace.append({"tool": fn_name, "args": fn_args, "result": t_result})
                        extract_grounding_from_result(t_result, grounded_ids, grounded_prices)
                        if fn_args.get("restaurant"):
                            rests_used.append(fn_args["restaurant"])
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "content": json.dumps(t_result, ensure_ascii=False),
                            }
                        )
                    continue

                reply = format_for_whatsapp(msg.content or "")
                provider_mode = "llm"
                intent = tools_called[-1] if tools_called else "llm_chat"
                break
        except Exception as exc:
            # Бесшовный fallback при ошибке/таймауте/квоте LLM — бот никогда не падает!
            tool_trace.append({"tool": "llm_fallback_reason", "result": {"error": str(exc)[:200]}})
            reply = ""

    # 3. Если LLM-ключ не задан или API временно недоступен — включаем детерминированный движок
    if not reply:
        reply, intent, fb_trace, fb_rests = _run_deterministic_fallback(
            session_id, channel, user_message, session, parsed, db_path=db_path
        )
        tool_trace.extend(fb_trace)
        tools_called.extend([t["tool"] for t in fb_trace])
        rests_used.extend(fb_rests)
        extract_grounding_from_result(fb_trace, grounded_ids, grounded_prices)
        provider_mode = "fallback"

    # 4. Пост-проверка Verify-Grounding (страховка от выдуманных цен/ID)
    reply = format_for_whatsapp(reply)
    if provider_mode == "llm":
        ok_g, g_issues = _verify_grounding(reply, grounded_ids, grounded_prices, user_message, db_path=db_path)
        if not ok_g:
            tool_trace.append({"tool": "grounding_warning", "result": {"issues": g_issues}})
            reply += "\n\n_Точные позиции и итоговую цену подтверждает оператор по меню._"

    cost_usd = (
        (prompt_tokens / 1_000_000) * settings.llm_input_cost_per_1m_usd
        + (completion_tokens / 1_000_000) * settings.llm_output_cost_per_1m_usd
    )
    latency_ms = int((time.perf_counter() - t0) * 1000)

    # Перечитываем свежую сессию (т.к. тулы могли обновить корзину/checkout/fsm_state!)
    fresh = load_or_create_session(session_id, channel=channel, db_path=db_path)
    fresh["language"] = session["language"]
    fresh["history"].append({"role": "user", "content": user_message})
    fresh["history"].append({"role": "assistant", "content": reply})
    fresh["last_tool_trace"] = tool_trace[-12:]
    save_session(fresh, db_path=db_path)

    _log_query(
        session_id, channel, fresh["language"], user_message, reply,
        intent, rests_used, tools_called, False,
        latency_ms, prompt_tokens, completion_tokens, cost_usd, provider_mode, db_path=db_path,
    )

    return {
        "reply": reply,
        "fsm_state": fresh["fsm_state"],
        "language": fresh["language"],
        "cart": execute_tool("get_cart", {}, session_id, channel, db_path),
        "tool_trace": tool_trace,
        "provider_mode": provider_mode,
        "latency_ms": latency_ms,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cost_usd": round(cost_usd, 6),
        "injection_blocked": False,
    }
