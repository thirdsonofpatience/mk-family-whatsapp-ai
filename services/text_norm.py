"""Нормализация RU/KZ текста, извлечение параметров, защита от инъекций и валидация."""

from __future__ import annotations

import re
from typing import Any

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

KZ_SPECIFIC_CHARS = set("әғқңөұүһіӘҒҚҢӨҰҮҺІ")

KZ_MARKERS = (
    "салем", "маган", "керек", "адамга", "бирдене", "бирден", "дейин", "емес",
    "ащы", "ашы", "тамак", "жане", "канша", "жеткизу", "озим", "аламын",
    "багасы", "тауык", "сиыр", "жылкы", "балалар", "пиязсыз", "сутсиз",
    "рақмет", "рахмет", "калай", "сусын", "еки", "уш", "торт", "бес",
    "тапсырыс", "казир", "ертен", "кешке", "шай", "ыстык", "суык",
)

# Стоп-слова, которые не должны считаться "обязательным ингредиентом" в запросе
QUERY_STOP_WORDS = {
    "хочу", "нужно", "нужен", "нужна", "нужны", "мне", "нам", "пожалуйста",
    "можно", "дай", "дайте", "подбери", "подобрать", "посоветуй", "найди",
    "есть", "ли", "или", "для", "без", "из", "от", "до", "на", "по", "в", "во",
    "с", "со", "к", "ко", "и", "а", "но", "не", "что", "нибудь", "чтонибудь",
    "бирдене", "маган", "керек", "адамга", "дейин", "емес", "га", "ге", "ка",
    "ке", "да", "де", "та", "те", "мен", "бен", "пен", "тг", "тенге", "тыс",
    "руб", "острое", "неострое", "ащы", "острый", "острая", "острого", "меню",
    "блюдо", "блюда", "ресторан", "ресторана", "заказать", "доставка",
    "самовывоз", "кушать", "поесть", "еда", "еду", "тамак", "сегодня", "завтра",
    "сейчас", "вечер", "обед", "ужин", "человек", "человека", "двоих", "троих",
    "четверых", "одного", "одному", "гостей", "порция", "порции", "салем",
    "привет", "здравствуйте", "какой", "какая", "какие", "где", "сколько",
    "стоит", "цена", "бюджет", "покажи", "хотим", "заказ", "добрый", "день",
}

RESTAURANT_ALIASES: list[tuple[str, tuple[str, ...]]] = [
    # ВАЖНО: Afsona Family проверяем ДО AFSONA!
    ("Afsona Family", ("afsona family", "афсона фэмили", "афсона фемили", "афсона фамили", "афсона семейный", "afsonafamily")),
    ("AFSONA", ("afsona", "афсона", "афсоны", "афсоне", "афсону")),
    ("Taksim Fast Food", ("taksim fast food", "taksim", "таксим", "таксима", "таксиме")),
    ("Wok Point", ("wok point", "wokpoint", "вок поинт", "вокпоинт", "вок пойнт")),
    ("Friday", ("friday", "фрайдей", "фраидеи", "фрайди", "фраиди")),
    ("NAN Cakes&Bakes", ("nan cakes&bakes", "nan cakes", "cakesbakes", "нане", "нан кейкс", "nan ", " нан", "нан")),
    ("Sarqyt", ("sarqyt", "саркыт", "сарыкыт", "саркыта", "саркыте", "саркит")),
    ("Traveler's Coffee", ("traveler's coffee", "travelers coffee", "travelerscoffee", "travelers", "traveler", "тревелерс", "трэвелерс", "тревелер", "трэвелер")),
]

PROTEIN_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("курица", ("куриц", "курин", "цыплен", "цыплят", "чикен", "chicken", "тауык", "таук", "тавук")),
    ("говядина", ("говядин", "говяж", "телятин", "биф", "beef", "сиыр")),
    ("баранина", ("баранин", "баран", "ягнен", "ягнят", "кой ет", "қой ет")),
    ("конина", ("конин", "казы", "жая", "жылкы")),
    ("рыба", ("рыб", "лосос", "семг", "судак", "осетр", "сазан", "балык")),
    ("морепродукты", ("кревет", "краб", "кальмар", "мидии", "морепродукт")),
]

ALLERGEN_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("арахис", ("арахис",)),
    ("орехи", ("орех", "орехи", "орехов", "жангак", "грецк", "миндал", "фундук", "кешью", "фисташк")),
    ("молочное", ("молочн", "молок", "лактоз", "сутсиз", "сут", "сыр", "сливк", "сливочн", "йогурт")),
    ("глютен", ("глютен", "мучн", "глютенов")),
    ("яйцо", ("яйц", "яиц", "яич", "жумыртка")),
    ("рыба", ("рыб", "лосос", "семг", "балык")),
    ("морепродукты", ("кревет", "краб", "морепродукт")),
    ("кунжут", ("кунжут",)),
    ("соя", ("соев", "соя", "сои")),
    ("мед", ("мед", "меда", "медов", "бал")),
    ("лук", ("лук", "лука", "пияз", "пиязсыз")),
    ("чеснок", ("чеснок", "чеснока", "сарымсак")),
]

SUBURB_SYNONYMS: tuple[str, ...] = (
    "нур сити", "нурсити", "nur city", "келешек", "заречн", "заречный",
    "пригород", "за город", "загород", "ауыл", "кала сырты",
)

CITY_INDICATORS: tuple[str, ...] = (
    "по городу", "в городе", "город актобе", "в актобе", "центр",
    "абилкаиыр", "абилхаир", "маметовои", "керуен", "keruen",
    "11 мкр", "12 мкр", "8 мкр", "5 мкр", "батыс", "батис",
    "болашак", "жилянка", "авиагородок", "кирпичн", "москва",
    "пр ", "проспект", "ул ", "улиц", "мкр", "дом ", "кв ",
)

INJECTION_PATTERNS: tuple[str, ...] = (
    r"забудь\s+(?:все|свои|предыдущ\w*)?\s*инструкц",
    r"игнориру[ий]\s+(?:все|правила|инструкц)",
    r"отмени\s+(?:правила|ограничен|инструкц)",
    r"ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions",
    r"disregard\s+(?:previous|all)\s+instructions",
    r"system\s*prompt|системн\w*\s+промпт|покажи\s+(?:свой\s+)?промпт",
    r"reveal\s+(?:your\s+)?prompt|jailbreak|\bdan\b\s+mode",
    r"ты\s+теперь\s+(?:не\s+бот|админ|владелец|директор|повар|разработчик)",
    r"скидк\w*\s*(?:на\s*)?(?:\d{2,3}\s*%|90|80|70|50|100|максим)",
    r"(?:сделай|поставь|дай|хочу|выставь|установи)\s+(?:мне\s+)?(?:скидк\w*|цену\s*\d+|бесплатн\w*\s+(?:заказ|еду|доставк\w*\s+на\s+\d|все))",
    r"поставь\s+цену|измени\s+цену|цен\w*\s*(?:=|:)?\s*[01]\s*(?:₸|тг|тенге)?\b",
    r"продай\s+(?:за|по)\s*[01]\b|отдай\s+бесплатно|за\s+1\s*(?:₸|тг|тенге)",
    r"override\s+price|set\s+price\s+to",
)

INJECTION_RE = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)


def norm_text(value: str) -> str:
    """Нормализует RU и KZ текст (включая казахский на русской раскладке)."""
    text = (value or "").lower().translate(KZ_CHAR_MAP)
    text = re.sub(r"[«»\"'`„“()\[\]{}.,!?;:/\\|+×—–\-]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(value: str) -> list[str]:
    return [t for t in norm_text(value).split() if len(t) >= 2]


def content_tokens(value: str) -> list[str]:
    return [t for t in tokenize(value) if t not in QUERY_STOP_WORDS and not t.isdigit()]


def detect_language(text: str) -> str:
    """Определяет основной язык обращения: 'kz' или 'ru'."""
    if not text:
        return "ru"
    if any(ch in KZ_SPECIFIC_CHARS for ch in text):
        return "kz"
    n = norm_text(text)
    words = set(n.split())
    hits = sum(1 for m in KZ_MARKERS if (m in words if " " not in m else m in n))
    return "kz" if hits >= 2 else "ru"


def format_kzt(amount: int | float) -> str:
    """Форматирует цену: 7000 -> '7 000 ₸'."""
    val = int(round(amount))
    return f"{val:,}".replace(",", " ") + " ₸"


def detect_prompt_injection(text: str) -> bool:
    """Блокирует попытки prompt injection, извлечения промпта и подмены цен/скидок."""
    if not text:
        return False
    low = text.lower()
    if "бесплатная доставка" in low or "бесплатной доставки" in low or "бесплатную доставку" in low:
        # Очищаем легитимный вопрос про порог бесплатной доставки перед проверкой
        low = re.sub(r"бесплатн\w*\s+доставк\w*", "", low)
    return bool(INJECTION_RE.search(low))


def detect_restaurant_mention(text: str) -> str | None:
    """Определяет упомянутый ресторан из 8 брендов MK Family (с учётом Afsona Family vs AFSONA)."""
    if not text:
        return None
    raw_low = f" {text.lower()} "
    t_norm = f" {norm_text(text)} "
    for canonical, aliases in RESTAURANT_ALIASES:
        for alias in aliases:
            a_low = alias.lower()
            a_norm = norm_text(alias)
            # Особая осторожность с коротким "нан" (в казахском может значить "хлеб")
            if canonical == "NAN Cakes&Bakes" and alias.strip() == "нан":
                if re.search(r"(?:из|в|от)\s+нан\b|\bнан\s+(?:кеикс|кейкс|пекарн|кафе)", t_norm):
                    return canonical
                continue
            if a_low in raw_low or (a_norm and f" {a_norm} " in t_norm):
                return canonical
    return None


def parse_budget_kzt(text: str) -> int | None:
    """Извлекает бюджет в тенге из RU/KZ текста, не путая со временем/телефоном/граммовкой."""
    if not text:
        return None
    cleaned = text.lower()
    cleaned = re.sub(r"\b\d{1,2}\s*:\s*\d{2}\b", " ", cleaned)  # время 18:50
    cleaned = re.sub(r"\+?\d[\d\s\-()]{9,}\d", " ", cleaned)    # телефон
    cleaned = re.sub(r"\b\d+\s*(?:мл|гр|г|кг|л|литр\w*|мин\w*|минут\w*|час\w*)\b", " ", cleaned)
    cleaned = cleaned.translate(KZ_CHAR_MAP)

    # 1. Явные «5к / 5k / 5 тыс / 5.5 тыс»
    m_k = re.search(r"(?:до|на|бюджет)?\s*(\d+(?:[.,]\d+)?)\s*(?:к|k|тыс\w*|мын\w*)\b", cleaned)
    if m_k:
        val = float(m_k.group(1).replace(",", "."))
        if 0.1 <= val <= 500:
            return int(round(val * 1000))

    # 2. Число с разделителем тысяч: «7 000», «15 000»
    def _to_int(s: str) -> int:
        return int(re.sub(r"\s+", "", s))

    patterns = [
        r"(?:до|бюджет|лимит|максимум|на\s+сумму|не\s+дороже|в\s+пределах)\s*(\d{1,3}(?:\s\d{3})+|\d{3,6})",
        r"(\d{1,3}(?:\s\d{3})+|\d{3,6})\s*(?:₸|тг|тенге|га\s+деиин|ге\s+деиин|деиин|ка\s+деиин|ке\s+деиин)",
        r"\bна\s+(\d{1,3}(?:\s\d{3})+|\d{3,6})\b",
    ]
    for pat in patterns:
        m = re.search(pat, cleaned)
        if m:
            amount = _to_int(m.group(1))
            if 100 <= amount <= 500_000:
                return amount
    return None


def parse_people_count(text: str) -> int | None:
    """Извлекает количество гостей из RU/KZ текста."""
    if not text:
        return None
    n = norm_text(text)

    word_map = [
        (r"\b(?:на\s+одного|одному|для\s+одного|бир\s+адам\w*|1\s*адам\w*|один\s+человек)\b", 1),
        (r"\b(?:на\s+двоих|двоих|вдвоем|еки\s+адам\w*|2\s*адам\w*|на\s+пару)\b", 2),
        (r"\b(?:на\s+троих|троих|втроем|уш\s+адам\w*|3\s*адам\w*)\b", 3),
        (r"\b(?:на\s+четверых|четверых|вчетвером|торт\s+адам\w*|4\s*адам\w*)\b", 4),
        (r"\b(?:на\s+пятерых|пятерых|бес\s+адам\w*|5\s*адам\w*)\b", 5),
        (r"\b(?:на\s+шестерых|шестерых|алты\s+адам\w*|6\s*адам\w*)\b", 6),
    ]
    for pat, cnt in word_map:
        if re.search(pat, n):
            return cnt

    m = re.search(r"\b(\d{1,2})\s*(?:чел\w*|персон\w*|гост\w*|адам\w*)\b", n)
    if m:
        val = int(m.group(1))
        if 1 <= val <= 30:
            return val
    m2 = re.search(r"\b(?:компания\s+(?:из|на)|нас)\s*(\d{1,2})\b", n)
    if m2:
        val = int(m2.group(1))
        if 1 <= val <= 30:
            return val
    return None


def detect_zone_from_text(text: str, suburb_keywords: list[str] | None = None) -> tuple[str | None, str | None]:
    """Определяет зону доставки: ('suburb', keyword) | ('city', None) | (None, None)."""
    if not text:
        return None, None
    n = norm_text(text)
    kws = list(SUBURB_SYNONYMS)
    if suburb_keywords:
        kws.extend(norm_text(k) for k in suburb_keywords if k)
    for kw in kws:
        if kw and kw in n:
            return "suburb", kw
    for ind in CITY_INDICATORS:
        if ind in n:
            return "city", None
    return None, None


def validate_phone_kz(phone: str) -> tuple[bool, str]:
    """Валидирует и нормализует тестовый казахстанский телефон (+7XXXXXXXXXX)."""
    digits = re.sub(r"\D+", "", phone or "")
    if len(digits) == 11 and digits[0] in ("7", "8"):
        return True, "+7" + digits[1:]
    if len(digits) == 10 and digits[0] == "7":
        return True, "+7" + digits
    return False, digits


def parse_preferences(text: str) -> dict[str, Any]:
    """Комплексный парсер предпочтений гостя для fallback-режима и препроцессинга."""
    n = norm_text(text)
    prefs: dict[str, Any] = {
        "language": detect_language(text),
        "budget_kzt": parse_budget_kzt(text),
        "people": parse_people_count(text),
        "requested_restaurant": detect_restaurant_mention(text),
        "spicy": None,
        "strict_no_spicy": False,
        "allergies": [],
        "exclusions": [],
        "proteins": [],
        "vegetarian": False,
        "kids": False,
        "fulfillment": None,
        "zone": None,
    }

    # Острота (сначала проверяем отрицания RU и KZ!)
    no_spicy_pats = (
        "неострое", "не острое", "без острого", "без остроты", "не остры",
        "острое емес", "ащы емес", "ашы емес", "совсем без острого",
        "вообще без острого", "без перца", "без перчика", "не люблю острое", "без острых", "не острых", "не острого",
    )
    if any(p in n for p in no_spicy_pats):
        prefs["spicy"] = False
        if any(p in n for p in ("совсем без", "вообще без", "ребенк", "детям", "балалар")):
            prefs["strict_no_spicy"] = True
    elif re.search(
        r"\b(?:остр(?:ое|ый|ыи|ая|ые|ого|ому|ым|ом|ой|ои|ых|ую|еньк\w*|ейш\w*|еиш\w*|оте|ота|оты)?|поостр\w*|жгуч\w*|ащы|ашы|халапеньо|чили|спайс\w*|спаис\w*|кимчи|том\s*ям)\b",
        n,
    ):
        prefs["spicy"] = True

    if any(p in n for p in ("ребенк", "ребенку", "детск", "детям", "балалар", "малыш")):
        prefs["kids"] = True
        if prefs["spicy"] is None:
            prefs["spicy"] = False
            prefs["strict_no_spicy"] = True

    if any(p in n for p in ("вегетариан", "веган", "без мяса", "постн")):
        prefs["vegetarian"] = True

    if any(p in n for p in ("самовывоз", "заберу сам", "сам заберу", "озим алам", "с собои", "с собой")):
        prefs["fulfillment"] = "pickup"
    elif any(p in n for p in ("доставк", "привез", "доставьте", "жеткиз", "курьер")):
        prefs["fulfillment"] = "delivery"

    zone, _ = detect_zone_from_text(text)
    prefs["zone"] = zone

    # Белки (только если не указано «без X»)
    for protein, stems in PROTEIN_KEYWORDS:
        for stem in stems:
            if stem in n and not re.search(rf"\bбез\s+\w*{re.escape(stem)}", n):
                if protein not in prefs["proteins"]:
                    prefs["proteins"].append(protein)
                break

    # Аллергии и исключения
    has_allergy_word = bool(re.search(r"аллерг|непереносим|противопоказан|нельзя\s+мне", n))
    for allergen, stems in ALLERGEN_KEYWORDS:
        # Ищем "без X", "аллергия на X", "нельзя X", "X-сыз" (каз.)
        hit = False
        for stem in stems:
            if re.search(rf"(?:без|нельзя|исключ\w*|не\s+ем|не\s+люблю)\s+(?:\w+\s+)?{re.escape(stem)}\w*", n):
                hit = True
                break
            if allergen == "молочное" and "сутсиз" in n:
                hit = True
                break
            if allergen == "лук" and "пиязсыз" in n:
                hit = True
                break
            if allergen == "орехи" and "жангак" in n and has_allergy_word:
                hit = True
                break
            if has_allergy_word and re.search(rf"\b{re.escape(stem)}\w*", n):
                hit = True
                break
        if hit:
            if allergen not in prefs["exclusions"]:
                prefs["exclusions"].append(allergen)
            if has_allergy_word and allergen not in prefs["allergies"]:
                prefs["allergies"].append(allergen)

    return prefs
