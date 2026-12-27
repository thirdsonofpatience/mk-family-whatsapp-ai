"""Загрузка MK_Family_menu_database.json в SQLite, обогащение тегов и аудит качества.

Запуск:
    python scripts/ingest_menu.py
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import get_settings
from db.database import init_db, transaction


KZ_CHAR_MAP = str.maketrans(
    {
        "ә": "а",
        "ғ": "г",
        "қ": "к",
        "ң": "н",
        "ө": "о",
        "ұ": "у",
        "ү": "у",
        "һ": "х",
        "і": "и",
        "ё": "е",
        "й": "и",
        "ъ": "",
        "ь": "",
    }
)


def norm_text(value: str) -> str:
    """Нормализует русский и казахский текст для поиска и сравнения."""
    text = (value or "").lower().translate(KZ_CHAR_MAP)
    text = re.sub(r"[«»\"'`„“()\[\]{}.,!?;:/\\|+×—–\-]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def norm_portion_key(value: str) -> str:
    """Нормализует граммовку для поиска дублей («1 литр» == «1литр»)."""
    return re.sub(r"(\d)\s+([а-яa-z])", r"\1\2", norm_text(value))


PROTEIN_PATTERNS: list[tuple[str, tuple[str, ...]]] = [
    ("курица", (
        "куриц", "курин", "цыплен", "цыплят", "чикен", "chicken",
        "наггетс", "стрипс", "тавук", "товук", "якитори", "кацу",
        "крылышк", "окороч",
    )),
    ("говядина", (
        "говядин", "говяж", "телятин", "биф", "beef", "ростбиф",
        "кабурга", "робеспьер", "бефстроганов", "кушбаши",
    )),
    ("баранина", (
        "баранин", "баран", "ягнен", "ягнят", "кореик", "курдюк", "курдюч",
    )),
    ("конина", (
        "конин", "казы", "жая", "карта", "казы кут", "камбар ет",
    )),
    ("верблюжатина", ("верблюж", "верблюд")),
    ("утка", ("утин", "утк")),
    ("перепел", ("перепелин", "перепел")),
    ("рыба", (
        "лосос", "семг", "судак", "осетр", "сазан", "рыба", "рыбы",
        "рыбой", "рыбу", "рыбн", "уха", "балык", "фиш", "fish", "филадельфи",
    )),
    ("морепродукты", (
        "кревет", "краб", "кальмар", "мидии", "морепродукт",
        "осьминог", "масаго", "эби",
    )),
]

PROTEIN_CHECK_GROUPS: dict[str, tuple[str, ...]] = {
    "курица": ("куриц", "курин", "цыплен", "чикен", "chicken", "грудк", "стрипс", "тавук", "товук", "крылышк", "окороч"),
    "говядина": ("говядин", "говяж", "телятин", "ростбиф", "фарш из говядин"),
    "баранина": ("баранин", "баран", "ягнен", "ягнят"),
    "конина": ("конин", "казы", "жая"),
    "рыба": ("лосос", "семг", "судак", "осетр", "сазан", "рыба", "рыбы", "рыбн"),
    "морепродукты": ("кревет", "краб", "кальмар", "мидии"),
}

ALLERGEN_SUBSTRING_PATTERNS: list[tuple[str, tuple[str, ...]]] = [
    ("арахис", ("арахис", "сникерс", "кумбао")),
    ("орехи", (
        "орех", "грецк", "миндал", "фундук", "кешью", "фисташк", "кедров",
        "пахлав", "джавис", "шобиет", "нутелл", "nutella", "пралин",
        "макарунс", "джезерь", "мухаммар", "песто",
    )),
    ("кунжут", ("кунжут", "симит", "хумус")),
    ("глютен", (
        "пшенич", "мук", "тест", "хлеб", "лаваш", "багет", "чиабатт",
        "тост", "булоч", "лепеш", "симит", "пиде", "пицц", "паст",
        "лапш", "удон", "рамен", "спагетт", "фетучин", "равиол", "лазан",
        "кускус", "булгур", "мант", "пельмен", "чучвар", "самс", "чебурек",
        "борек", "хачапури", "чуду", "баурсак", "круассан", "панкеик",
        "вафл", "блин", "паниров", "кляр", "сухар", "крутон", "гренк",
        "бисквит", "торт", "пирожн", "печенье", "печенья", "печеньем",
        "гранол", "овсян", "пшениц", "катаиф", "кадаиф", "чак чак",
        "начос", "тортиль", "соев", "бида", "жаим", "салм", "гульханум",
        "бешбармак", "лагман", "нарын", "кеспе", "угра", "тушпара",
    )),
    ("яйцо", (
        "яиц", "яич", "омлет", "глазун", "пашот", "скрембл",
        "шакшук", "менемен", "майонез", "безе", "макарунс", "желтк",
    )),
    ("рыба", ("лосос", "семг", "судак", "осетр", "сазан", "рыба", "рыбы", "рыбой", "рыбн", "уха", "балык", "фиш")),
    ("морепродукты", ("кревет", "краб", "кальмар", "мидии", "морепродукт", "масаго", "устричн")),
    ("соя", ("соев", "терияки", "эдамаме", "эдамам")),
]

# Защита от ложных срабатываний («медальоны» != «мед», «печеный» != «печень»)
HONEY_RE = re.compile(r"\b(?:мед|меда|меду|медом|медов\w*|балкаимак|чак\s+чак|пахлав\w*)\b")
DAIRY_RE = re.compile(
    r"(?:сыр\w*|моцарелл\w*|чеддер\w*|пармезан\w*|брынз\w*|сулугуни|дорблю|"
    r"гауд\w*|страчателл\w*|маскарпоне|гальбани|galbani|сливк\w*|сливочн\w*|"
    r"йогурт\w*|айран\w*|кумыс\w*|кымыз\w*|шубат\w*|творог\w*|творожн\w*|"
    r"сметан\w*|крем\s+чиз\w*|сгущ\w*|морожен\w*|каимак\w*|балкаимак\w*|"
    r"иримшик\w*|курт\w*|сузбе|катык\w*|милкшеик\w*|капучино|латте|\bраф\b|\bфет[ауеы]\b)"
)
COW_MILK_RE = re.compile(
    r"(?<!кокосовом\s)(?<!кокосовое\s)(?<!кокосового\s)(?<!миндальном\s)(?<!миндальное\s)(?<!миндального\s)\bмолок\w*\b"
)
PLANT_MILK_ONLY_RE = re.compile(r"(?:кокосов|миндальн)\w*\s+молок")

ONION_RE = re.compile(r"\bлук(?!ов\w*\s+кольц\w*)\w*|\bлука\b|\bлуком\b")
GARLIC_RE = re.compile(r"\bчеснок\w*|\bчесноч\w*")

NON_VEG_RE = re.compile(
    r"(?:колбас\w*|ветчин\w*|грудинк\w*|сосиск\w*|пепперони|пеперони|салями|"
    r"сервелат\w*|суджук\w*|митбол\w*|котлет\w*|фарш\w*|\bпечен(?:ь|и|ью)\b|"
    r"курдюк\w*|курдюч\w*|казы|жая|ростбиф\w*|люля|кебаб\w*|шашлык\w*|"
    r"бужы|шужык\w*|асып\w*|куырдак\w*|субпродукт\w*|требух\w*|сухожил\w*|"
    r"костн\w*|сахарн\w*\s+кост\w*|кореик\w*|лытк\w*|"
    r"курин\w*\s+бульон\w*|мясн\w*\s+бульон\w*|рыбн\w*\s+бульон\w*|говяж\w*\s+бульон\w*)"
)

SPICY_CONFLICT_PATTERNS: tuple[str, ...] = (
    "спайс соус", "спаис соус", "спайси", "спаиси", "spicy",
    "халапеньо", "халапень", "чили", "sweet chili", "свит чили",
    "кимчи", "том ям", "острый перец", "острыи перец", "острым перцем",
    "острая", "острый вкус", "острыи вкус", "приятной остротой",
    "приятнои остротои", "легкой остроты", "легкои остроты",
    "остро сладк", "яннем",
)

GENERIC_TEMPLATE_DESCRIPTIONS: tuple[str, ...] = (
    "фруктовый сок «пико» в ассортименте",
    "детский напиток",
    "кофейный напиток, состоящий из эспрессо, молока и молочной пены",
    "популярный кофейный напиток, состоящий из эспрессо и горячего молока",
    "двойной эспрессо с добавлением горячей воды",
    "домашний компот из сезонных ягод и фруктов или из сухофруктов",
    "молочный шоколад тает, золотистый катаифи хрустит",
    "нежный молочный шоколад с хрустящей фисташковой начинкой",
    "нежная хрустящая пахлава с фисташковой стружкой",
    "хрустящая пахлава с большим количеством фисташек",
    "хрустящая пахлава с насыщенной начинкой из грецкого ореха",
    "ягодно-фруктовый газированный лимонад с чёрной смородиной",
)

SEED_SYNONYMS: list[tuple[str, str, str]] = [
    ("турецк", "Taksim Fast Food", "cuisine"),
    ("турция", "Taksim Fast Food", "cuisine"),
    ("донер", "Taksim Fast Food", "cuisine"),
    ("донар", "Taksim Fast Food", "cuisine"),
    ("дурум", "Taksim Fast Food", "cuisine"),
    ("азиатск", "Wok Point", "cuisine"),
    ("паназиатск", "Wok Point", "cuisine"),
    ("вок", "Wok Point", "cuisine"),
    ("воке", "Wok Point", "cuisine"),
    ("рамен", "Wok Point", "cuisine"),
    ("суши", "Wok Point", "cuisine"),
    ("роллы", "Wok Point", "cuisine"),
    ("онигири", "Wok Point", "cuisine"),
    ("казахск", "Sarqyt", "cuisine"),
    ("казахская", "Sarqyt", "cuisine"),
    ("национальн", "Sarqyt", "cuisine"),
    ("бешбармак", "Sarqyt", "cuisine"),
    ("куырдак", "Sarqyt", "cuisine"),
    ("кумыс", "Sarqyt", "cuisine"),
    ("шубат", "Sarqyt", "cuisine"),
    ("узбекск", "AFSONA", "cuisine"),
    ("восточн", "AFSONA", "cuisine"),
    ("плов", "AFSONA", "cuisine"),
    ("лагман", "AFSONA", "cuisine"),
    ("манты", "AFSONA", "cuisine"),
    ("семейн", "Afsona Family", "cuisine"),
    ("детск", "Afsona Family", "cuisine"),
    ("пекарн", "NAN Cakes&Bakes", "cuisine"),
    ("завтрак", "NAN Cakes&Bakes", "cuisine"),
    ("круассан", "NAN Cakes&Bakes", "cuisine"),
    ("торт", "NAN Cakes&Bakes", "cuisine"),
    ("пахлава", "NAN Cakes&Bakes", "cuisine"),
    ("кофе", "Traveler's Coffee", "cuisine"),
    ("кофейн", "Traveler's Coffee", "cuisine"),
    ("капучино", "Traveler's Coffee", "cuisine"),
    ("латте", "Traveler's Coffee", "cuisine"),
    ("раф", "Traveler's Coffee", "cuisine"),
    ("халал", "Friday", "cuisine"),
    ("шаурма", "дурум", "dish"),
    ("шаварма", "дурум", "dish"),
    ("шаверма", "дурум", "dish"),
    ("донар", "донер", "dish"),
    ("денер", "донер", "dish"),
    ("тауык", "курица", "dish"),
    ("таук", "курица", "dish"),
    ("сиыр", "говядина", "dish"),
    ("кой", "баранина", "dish"),
    ("жылкы", "конина", "dish"),
    ("балык", "рыба", "dish"),
    ("сорпа", "суп", "dish"),
    ("шурпа", "суп", "dish"),
    ("шай", "чай", "dish"),
    ("коже", "коже", "dish"),
    ("палау", "плов", "dish"),
    ("нан", "лепешка", "dish"),
    ("бауырсак", "баурсаки", "dish"),
    ("тутти", "сладк", "dish"),
    ("татти", "сладк", "dish"),
    ("ащы", "острое", "diet"),
    ("ашы", "острое", "diet"),
    ("ащы емес", "неострое", "diet"),
    ("острое емес", "неострое", "diet"),
    ("пиязсыз", "без лука", "diet"),
    ("сутсиз", "без молочного", "diet"),
    ("балалар", "детское меню", "diet"),
    ("веган", "вегетарианское", "diet"),
    ("вегетариан", "вегетарианское", "diet"),
    ("жангак", "орехи", "allergy"),
    ("орех", "орехи", "allergy"),
    ("арахис", "арахис", "allergy"),
    ("глютен", "глютен", "allergy"),
    ("сут", "молочное", "allergy"),
    ("лактоз", "молочное", "allergy"),
    ("нур сити", "suburb", "suburb"),
    ("нурсити", "suburb", "suburb"),
    ("келешек", "suburb", "suburb"),
    ("заречный", "suburb", "suburb"),
    ("заречн", "suburb", "suburb"),
    ("пригород", "suburb", "suburb"),
    ("ауыл", "suburb", "suburb"),
    ("кала сырты", "suburb", "suburb"),
]


def detect_dish_type(item: dict[str, Any]) -> str:
    cat = norm_text(item.get("category", ""))
    name = norm_text(item.get("name", ""))
    if "комбо" in cat or "комбо" in name:
        return "combo"
    if "детск" in cat:
        return "kids"
    if any(k in cat for k in ("напитк", "лимонад", "чаи", "чай", "кисломолочн")):
        return "drink"
    if any(k in cat for k in ("десерт", "пахлав", "сладост")):
        return "dessert"
    if "снек" in cat and "шоколад" in name:
        return "dessert"
    if "соус" in cat:
        return "sauce"
    if "суп" in cat:
        return "soup"
    if "салат" in cat:
        return "salad"
    if any(k in cat for k in ("завтрак", "боул брекфест")):
        return "breakfast"
    if any(k in cat for k in ("выпечк", "хлеб", "тесто")):
        return "bakery"
    if "гарнир" in cat:
        return "side"
    if any(k in cat for k in ("закуск", "снек")):
        if any(k in name for k in ("бургер", "сэндвич", "ролл", "кесадилья", "фиш энд чипс", "чикен энд чипс")):
            return "main"
        return "snack"
    if "спешл" in cat:
        if any(k in name for k in ("латте", "лимонад", "аис ти", "чаи", "кофе", "смузи")):
            return "drink"
        if "салат" in name:
            return "salad"
        if "суп" in name:
            return "soup"
        if any(k in name for k in ("вафл", "торт", "чизкеик", "десерт")):
            return "dessert"
        if any(k in name for k in ("завтрак", "бенедикт", "менемен", "сырник", "круассан с авокадо")):
            return "breakfast"
        if any(k in name for k in ("стрипс", "наггетс", "сырн палочк", "якитори")):
            return "snack"
    return "main"


def detect_proteins(item: dict[str, Any]) -> list[str]:
    text = norm_text(
        " ".join(
            [
                item.get("name", ""),
                item.get("composition", ""),
                item.get("description", ""),
            ]
        )
    )
    found: list[str] = []
    auto_p = norm_text(item.get("main_protein_auto", ""))
    valid_proteins = {p for p, _ in PROTEIN_PATTERNS}
    if auto_p and auto_p in valid_proteins:
        found.append(auto_p)

    name_norm = norm_text(item.get("name", ""))
    for protein, stems in PROTEIN_PATTERNS:
        if protein in found:
            continue
        if any(stem in text for stem in stems):
            found.append(protein)

    if not found:
        if any(
            k in text
            for k in (
                "шашлык", "кебаб", "мясн", "котлет", "фарш",
                "требух", "субпродукт", "суджук", "пепперони",
                "сервелат", "салями", "колбас", "печень",
            )
        ):
            found.append("курица" if ("куриц" in name_norm or "чикен" in name_norm) else "мясо")

    if not found and any(
        k in name_norm for k in ("омлет", "яичниц", "менемен", "скрэмбл", "скрембл", "шакшук")
    ):
        found.append("яйцо")

    return found


def detect_allergens_and_diet(item: dict[str, Any], proteins: list[str], dish_type: str) -> dict[str, Any]:
    raw_full = " ".join(
        [
            item.get("name", ""),
            item.get("composition", ""),
            item.get("description", ""),
        ]
    )
    text_norm = norm_text(raw_full)
    text_lower = raw_full.lower()

    allergens: set[str] = set()
    for allergen, stems in ALLERGEN_SUBSTRING_PATTERNS:
        if any(stem in text_norm for stem in stems):
            allergens.add(allergen)

    if HONEY_RE.search(text_norm):
        allergens.add("мед")

    dairy = bool(DAIRY_RE.search(text_norm))
    if COW_MILK_RE.search(text_lower):
        dairy = True
    if ("кокосов" in text_norm or "миндальн" in text_norm) and "латте на " in text_norm:
        dairy = False
    if "капучино на кокосовом" in text_norm:
        dairy = True
    if any(k in text_norm for k in ("шоколад", "нутелл", "nutella", "крем чиз", "тирамису")):
        dairy = True
    if dish_type == "drink" and any(
        k in text_norm for k in ("милкшеик", "коктеил", "аиран", "кумыс", "шубат", "коже", "капучино", "латте")
    ):
        if not PLANT_MILK_ONLY_RE.search(text_lower) or "капучино на кокосовом" in text_norm:
            dairy = True
    if dairy:
        allergens.add("молочное")

    onion = bool(ONION_RE.search(text_norm))
    garlic = bool(GARLIC_RE.search(text_norm))

    non_veg_proteins = {
        "курица", "говядина", "баранина", "конина", "верблюжатина",
        "утка", "перепел", "рыба", "морепродукты", "мясо",
    }
    has_non_veg = bool(set(proteins) & non_veg_proteins) or bool(NON_VEG_RE.search(text_norm))
    is_veg_candidate = (not has_non_veg) and dish_type not in ("sauce",)

    kids_menu = (dish_type == "kids") or any(
        k in norm_text(item.get("name", ""))
        for k in ("детск", "киндер", "кроки", "мишки барни", "цыплята твити")
    )

    return {
        "allergens": sorted(allergens),
        "dairy_mentioned": int(dairy),
        "onion_mentioned": int(onion),
        "garlic_mentioned": int(garlic),
        "nuts_mentioned": int("орехи" in allergens),
        "peanut_mentioned": int("арахис" in allergens),
        "gluten_mentioned": int("глютен" in allergens),
        "egg_mentioned": int("яйцо" in allergens),
        "fish_mentioned": int("рыба" in allergens),
        "seafood_mentioned": int("морепродукты" in allergens),
        "is_vegetarian_candidate": int(is_veg_candidate),
        "is_kids_menu": int(kids_menu),
    }


def detect_serves_people(item: dict[str, Any]) -> int:
    combined = norm_text(
        " ".join(
            [
                item.get("name", ""),
                item.get("composition", ""),
                item.get("description", ""),
            ]
        )
    )
    m = re.search(r"(?:на|от)\s*(\d)\s*(?:-|до)?\s*(\d)?\s*(?:человек|персон|х\b|чел)", combined)
    if m:
        return int(m.group(1))
    if any(k in combined for k in ("на двоих", "свидание", "дуэт", "на 2 персона", "на 2 персон", "на 2х")):
        return 2
    if "на 3 4" in combined or "3 4х" in combined:
        return 3
    if any(k in combined for k in ("на 4х", "на компанию от 4", "на 4 человек")):
        return 4
    if any(k in combined for k in ("на 5 6", "5 6 человек", "5 6 персон")):
        return 5
    if any(k in combined for k in ("на 6 8", "6 8 человек")):
        return 6
    if "дурум бокс" in combined or (item.get("weight_g") or 0) >= 1400:
        return 3
    if (item.get("category") == "Блюда на компанию") or ("ассорти" in combined and (item.get("weight_g") or 0) >= 1000):
        return 4
    if "на компанию" in combined:
        return 3
    return 1


def detect_spiciness_flags(item: dict[str, Any]) -> dict[str, int]:
    spiciness_raw = (item.get("spiciness") or "неострое").strip().lower()
    note = (item.get("spiciness_note") or "").lower()
    desc = norm_text(item.get("description", ""))
    name = norm_text(item.get("name", ""))
    full = f"{name} {desc}"

    is_spicy_raw = spiciness_raw == "острое"
    pepper_on_side = (
        "острым перцем" in note
        or "острым перчиком" in desc
        or "острыи перчик" in desc
        or "сладким и острым перцем" in desc
    )
    is_piquant = ("пикантный" in note) or ("остринка" in note)
    spicy_conflict = (not is_spicy_raw) and any(p in full for p in SPICY_CONFLICT_PATTERNS)

    return {
        "contains_pepper_on_side": int(pepper_on_side),
        "is_piquant_note": int(is_piquant),
        "spicy_in_text_conflict": int(spicy_conflict),
        "is_spicy_effective": int(is_spicy_raw or spicy_conflict),
    }


def detect_portion_issues(item: dict[str, Any], dish_type: str) -> tuple[int, str]:
    portion = (item.get("portion") or "").strip()
    if not portion:
        return 0, ""
    p_low = portion.lower()
    has_unit = any(u in p_low for u in ("гр", "г", "мл", "л", "литр", "кг", "шт"))
    if not has_unit:
        return 1, f"в поле portion указано «{portion}» без единицы измерения (гр/мл)"
    if dish_type == "drink" and ("гр" in p_low and "мл" not in p_low and "литр" not in p_low):
        return 1, f"у напитка указан вес «{portion}» вместо объёма в мл"
    return 0, ""


def detect_name_desc_warnings(
    item: dict[str, Any],
    spiciness_flags: dict[str, int],
    portion_warning: str,
    dup_desc_map: dict[tuple[str, str], list[dict[str, Any]]],
    dup_exact_first: dict[tuple[str, str, str, int], str],
) -> tuple[list[str], str | None]:
    warnings: list[str] = []
    name_norm = norm_text(item.get("name", ""))
    desc_raw = (item.get("description") or "").strip()
    desc_norm = norm_text(desc_raw)
    rest = item.get("restaurant", "")
    item_id = item["id"]

    if desc_norm:
        for expected_protein, stems in PROTEIN_CHECK_GROUPS.items():
            if any(s in name_norm for s in stems):
                other_found: list[str] = []
                for other_protein, other_stems in PROTEIN_CHECK_GROUPS.items():
                    if other_protein == expected_protein:
                        continue
                    if any(os in desc_norm for os in other_stems):
                        other_found.append(other_protein)
                expected_in_desc = any(s in desc_norm for s in stems)
                if other_found and not expected_in_desc:
                    warnings.append(
                        f"в названии указано «{expected_protein}», а в описании — {', '.join(other_found)}"
                    )
                break

    if "лазанья" in name_norm and ("ризони" in desc_norm or "митбол" in desc_norm):
        warnings.append("название «Лазанья», но в описании указаны митболы с пастой ризони")
    if "пунш" in name_norm and "мохито" in desc_norm:
        warnings.append("название «Пунш ягодный», но описание скопировано от лимонада «Мохито»")
    if "цезарь" in name_norm and "бургер" not in name_norm and "пицц" not in name_norm and desc_norm:
        if not any(k in desc_norm for k in ("пармезан", "аисберг", "цезарь", "стрипс", "курин")):
            warnings.append("название «Цезарь», но в описании указан другой салат (проверить состав на кухне)")
    if any(k in name_norm for k in ("кока кола", "спраит", "фанта")) and "негазирован" in desc_norm:
        warnings.append("название газированного напитка, но в описании написано «негазированный»")

    if spiciness_flags["spicy_in_text_conflict"]:
        warnings.append("в базе отмечено «неострое», но в описании упоминается острый/спайси соус или перец")

    if desc_norm and len(desc_norm) >= 35:
        is_generic = any(desc_raw.lower().startswith(g) for g in GENERIC_TEMPLATE_DESCRIPTIONS)
        if not is_generic:
            peers = dup_desc_map.get((rest, desc_norm), [])
            other_names = sorted({p["name"] for p in peers if norm_text(p["name"]) != name_norm})
            if other_names:
                warnings.append(
                    f"описание совпадает с другим блюдом меню («{', '.join(other_names[:2])}») — возможна ошибка копирования на сайте"
                )

    exact_key = (rest, name_norm, norm_portion_key(item.get("portion", "")), int(item["price_kzt"]))
    duplicate_of_id: str | None = None
    if exact_key not in dup_exact_first:
        dup_exact_first[exact_key] = item_id
    elif dup_exact_first[exact_key] != item_id:
        duplicate_of_id = dup_exact_first[exact_key]
        warnings.append(f"полный дубль позиции {duplicate_of_id}")

    if portion_warning:
        warnings.append(portion_warning)

    return warnings, duplicate_of_id


def ingest(json_path: Path | None = None, db_path: Path | None = None) -> dict[str, Any]:
    settings = get_settings()
    src = json_path or settings.json_abs_path
    dst = db_path or settings.db_abs_path

    if not src.exists():
        raise FileNotFoundError(f"Файл базы не найден: {src}")

    raw = json.loads(src.read_text(encoding="utf-8"))
    init_db(dst)

    dup_desc_map: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for item in raw["menu"]:
        d_norm = norm_text(item.get("description", ""))
        if d_norm:
            dup_desc_map[(item["restaurant"], d_norm)].append(item)

    dup_exact_first: dict[tuple[str, str, str, int], str] = {}
    audit_warnings: list[dict[str, Any]] = []
    stats_dish_type: Counter[str] = Counter()
    stats_proteins: Counter[str] = Counter()
    stats_allergens: Counter[str] = Counter()
    enriched_count_protein = 0

    with transaction(dst) as conn:
        conn.execute("DELETE FROM menu_items_fts;")
        conn.execute("DELETE FROM menu_items;")
        conn.execute("DELETE FROM branches;")
        conn.execute("DELETE FROM restaurants;")
        conn.execute("DELETE FROM delivery_config;")
        conn.execute("DELETE FROM source_notes;")
        conn.execute("DELETE FROM synonyms;")
        conn.execute("DELETE FROM db_meta;")

        meta_rows = [
            ("updated", str(raw.get("updated", ""))),
            ("currency", str(raw.get("currency", "KZT"))),
            ("source_file", src.name),
            ("total_items", str(len(raw.get("menu", [])))),
        ]
        conn.executemany("INSERT INTO db_meta(key, value) VALUES (?, ?);", meta_rows)
        conn.executemany("INSERT INTO source_notes(note) VALUES (?);", [(n,) for n in raw.get("notes", [])])

        d = raw["delivery"]
        conn.execute(
            """
            INSERT INTO delivery_config(
                id, hours_text, opens, closes,
                courier_from_kzt, free_from_city_kzt, free_from_suburb_kzt,
                suburb_keywords_json, min_minutes, pickup_enabled, final_price_note
            ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                d["hours"],
                d["opens"],
                d["closes"],
                int(d["courier_from_kzt"]),
                int(d["free_from_city_kzt"]),
                int(d["free_from_suburb_kzt"]),
                json.dumps(d["suburb"], ensure_ascii=False),
                int(d["min_minutes"]),
                1 if d.get("pickup") else 0,
                d["final_price"],
            ),
        )

        for rest in raw["restaurants"]:
            conn.execute(
                """
                INSERT INTO restaurants(name, cuisine, cuisine_norm, hours_source, positions, source_url)
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (
                    rest["name"],
                    rest["cuisine"],
                    norm_text(rest["cuisine"]),
                    rest["hours_source"],
                    int(rest["positions"]),
                    rest["source_url"],
                ),
            )
            for branch in rest["branches"]:
                conn.execute(
                    """
                    INSERT INTO branches(restaurant_name, address, opens, closes)
                    VALUES (?, ?, ?, ?);
                    """,
                    (rest["name"], branch["address"], branch["opens"], branch["closes"]),
                )

        for item in raw["menu"]:
            dish_type = detect_dish_type(item)
            proteins = detect_proteins(item)
            if not (item.get("main_protein_auto") or "").strip() and proteins:
                enriched_count_protein += 1

            diet = detect_allergens_and_diet(item, proteins, dish_type)
            sp = detect_spiciness_flags(item)
            serves = detect_serves_people(item)
            portion_missing, portion_warn = detect_portion_issues(item, dish_type)
            warnings, dup_of = detect_name_desc_warnings(
                item, sp, portion_warn, dup_desc_map, dup_exact_first
            )
            warning_str = "; ".join(warnings)

            if warnings:
                audit_warnings.append(
                    {
                        "id": item["id"],
                        "restaurant": item["restaurant"],
                        "name": item["name"],
                        "portion": item.get("portion", ""),
                        "price_kzt": item["price_kzt"],
                        "warnings": warnings,
                    }
                )

            stats_dish_type[dish_type] += 1
            for p in proteins:
                stats_proteins[p] += 1
            for a in diet["allergens"]:
                stats_allergens[a] += 1

            name_norm = norm_text(item["name"])
            search_text = norm_text(
                " ".join(
                    [
                        item["restaurant"],
                        item["category"],
                        item["name"],
                        item.get("composition", ""),
                        item.get("description", ""),
                        " ".join(proteins),
                        dish_type,
                    ]
                )
            )

            conn.execute(
                """
                INSERT INTO menu_items(
                    id, restaurant, category, name, name_norm,
                    price_kzt, old_price_kzt, portion, weight_g, volume_ml,
                    composition, description, source_url,
                    spicy_raw, spiciness_raw, spiciness_note, main_protein_auto,
                    protein_tags_json, allergen_mentions_json, dish_type,
                    is_combo, is_drink, is_dessert, is_salad, is_soup,
                    is_bakery, is_breakfast, is_side, is_sauce,
                    is_kids_menu, is_vegetarian_candidate,
                    dairy_mentioned, onion_mentioned, garlic_mentioned,
                    nuts_mentioned, peanut_mentioned, gluten_mentioned,
                    egg_mentioned, fish_mentioned, seafood_mentioned,
                    contains_pepper_on_side, is_piquant_note,
                    spicy_in_text_conflict, is_spicy_effective,
                    serves_people, portion_missing_unit, duplicate_of_id,
                    data_warning, search_text
                ) VALUES (
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?,
                    ?, ?,
                    ?, ?, ?,
                    ?, ?
                );
                """,
                (
                    item["id"],
                    item["restaurant"],
                    item["category"],
                    item["name"],
                    name_norm,
                    int(item["price_kzt"]),
                    int(item["old_price_kzt"]) if item.get("old_price_kzt") is not None else None,
                    item.get("portion", ""),
                    int(item["weight_g"]) if item.get("weight_g") is not None else None,
                    int(item["volume_ml"]) if item.get("volume_ml") is not None else None,
                    item.get("composition", ""),
                    item.get("description", ""),
                    item["source_url"],
                    item.get("spicy", ""),
                    item.get("spiciness", "неострое"),
                    item.get("spiciness_note", ""),
                    item.get("main_protein_auto", ""),
                    json.dumps(proteins, ensure_ascii=False),
                    json.dumps(diet["allergens"], ensure_ascii=False),
                    dish_type,
                    int(dish_type == "combo"),
                    int(dish_type == "drink"),
                    int(dish_type == "dessert"),
                    int(dish_type == "salad"),
                    int(dish_type == "soup"),
                    int(dish_type == "bakery"),
                    int(dish_type == "breakfast"),
                    int(dish_type == "side"),
                    int(dish_type == "sauce"),
                    diet["is_kids_menu"],
                    diet["is_vegetarian_candidate"],
                    diet["dairy_mentioned"],
                    diet["onion_mentioned"],
                    diet["garlic_mentioned"],
                    diet["nuts_mentioned"],
                    diet["peanut_mentioned"],
                    diet["gluten_mentioned"],
                    diet["egg_mentioned"],
                    diet["fish_mentioned"],
                    diet["seafood_mentioned"],
                    sp["contains_pepper_on_side"],
                    sp["is_piquant_note"],
                    sp["spicy_in_text_conflict"],
                    sp["is_spicy_effective"],
                    serves,
                    portion_missing,
                    dup_of,
                    warning_str,
                    search_text,
                ),
            )

            conn.execute(
                """
                INSERT INTO menu_items_fts(id, restaurant, category, name, name_norm, search_text)
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (item["id"], item["restaurant"], item["category"], item["name"], name_norm, search_text),
            )

        conn.executemany(
            "INSERT OR IGNORE INTO synonyms(term, canonical, kind) VALUES (?, ?, ?);",
            [(norm_text(t), c, k) for t, c, k in SEED_SYNONYMS],
        )

    report = {
        "updated": raw.get("updated"),
        "total_restaurants": len(raw["restaurants"]),
        "total_branches": sum(len(r["branches"]) for r in raw["restaurants"]),
        "total_items": len(raw["menu"]),
        "proteins_filled_beyond_auto": enriched_count_protein,
        "dish_type_distribution": dict(stats_dish_type),
        "protein_distribution": dict(stats_proteins),
        "allergen_mentions_distribution": dict(stats_allergens),
        "spicy_raw_count": sum(1 for x in raw["menu"] if x.get("spiciness") == "острое"),
        "warnings_count": len(audit_warnings),
        "warnings": audit_warnings,
    }
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    (settings.reports_dir / "menu_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    summary = ingest()
    print("=== MK Family Menu Ingest Completed ===")
    print(f"Ресторанов: {summary['total_restaurants']} | Филиалов: {summary['total_branches']}")
    print(f"Позиций загружено: {summary['total_items']}")
    print(f"Обогащено белком (где main_protein_auto был пуст): {summary['proteins_filled_beyond_auto']}")
    print(f"Острых (исходная разметка): {summary['spicy_raw_count']}")
    print(f"Найдено предупреждений / расхождений данных: {summary['warnings_count']}")
    print("Типы блюд:", json.dumps(summary["dish_type_distribution"], ensure_ascii=False))
    print("Первые 12 предупреждений аудита:")
    for w in summary["warnings"][:12]:
        print(f"  - [{w['id']}] {w['restaurant']} | {w['name']}: {'; '.join(w['warnings'])}")
