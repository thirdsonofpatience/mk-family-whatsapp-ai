# MK Family — AI-гид по ресторанам в WhatsApp (QUATATHON)

Двуязычный (RU / KZ / русская раскладка без диакритики) AI-консьерж для **8 ресторанов (9 филиалов, 763 позиции `MK001`–`MK763`)** ресторанной группы **MK Family** (Актобе, `Asia/Aqtobe`, UTC+5).

## Ключевая архитектура
- **LLM = понимание языка и живой ответ** (OpenAI-compatible: `gpt-4o-mini` / `gemini-3.5-flash-lite` + встроенный детерминированный fallback без API-ключа!).
- **Python = факты, расчёты и безопасность**: гибридный поиск (SQL + FTS5 + `rapidfuzz` + RRF), оптимизатор набора под бюджет, точные часы 9 филиалов (`24:00`, `01:00`, `02:00`), `min_minutes=60`, пороги `7 000 / 15 000 ₸`, Split-Cart, Upsell, проверка аллергий и `data_warning`.

## Реализовано
### Уровень 1 (100%)
- Понимание RU / KZ / KZ в русской раскладке (`маган еки адамга бирдеңе, острое емес, 7000 га дейин`) / опечаток (`донар`, `шаурма`, `воке`).
- Подбор 1–2 ресторанов с объяснением «почему».
- Подбор блюд под бюджет и число гостей + уточняющие вопросы при размытом «до 5 000 ₸».
- Умные допродажи: строго 1 позиция из того же ресторана, без превышения бюджета без согласия, стоп после отказа (`upsell_declined`).
- Проверка часов (вкл. 2 филиала Traveler's Coffee), окна доставки `10:00–24:00`, `min_minutes=60`, зон `7 000 / 15 000 ₸`.
- Полный цикл оформления (имитация оплаты, тестовые номера, явное `confirmed=True`).

### 3 надёжных бонуса Уровня 2
1. **Заказ из нескольких ресторанов (Split-Cart)** — единая корзина с отдельным расчётом доставки и часов по каждому бренду.
2. **Ограничения, аллергии и аудит меню** — честный отказ от гарантии при неполном составе, `spiciness_note` (острый перчик рядом!), `+258` обогащённых белковых тегов, `34` автоматически найденных расхождения на сайте (`MK009`/`MK013`, `MK066`/`MK067`, `MK087`, `MK113`, `MK193`/`MK194`, `MK375`/`MK376`, `MK384`).
3. **Live Operator Dashboard (`/dashboard`)** — Split-заказы, эскалации аллергий, **«Что искали, но не нашли»**, аудит меню, задержка, токены и стоимость.

### Безопасность (Уровень 3)
- **Только официальные WhatsApp API** (`Twilio WhatsApp Sandbox` и `Meta WhatsApp Cloud API`). Никаких серых библиотек!
- Идемпотентность webhook по `MessageSid` / `message_id`, rate limit, блокировка Prompt Injection и скидок 90%, verify-grounding по ID и ценам, только тестовые данные.

## Быстрый старт за 3 минуты
```bash
pip install -r requirements.txt
cp .env.example .env
python scripts/ingest_menu.py
python tests/run_evals.py
uvicorn app.main:app --reload
```

На Windows можно просто запустить **`start.bat`**.
- Веб-чат: `http://localhost:8000`
- Панель оператора: `http://localhost:8000/dashboard`
- API docs: `http://localhost:8000/docs`

## Подключение настоящего WhatsApp — Twilio Sandbox (официально)
1. Зарегистрируйтесь на `twilio.com` (бесплатный Trial).
2. Откройте **Messaging → Try it out → Send a WhatsApp message**.
3. Запишите номер Sandbox (обычно `+1 415 523 8886`) и ваш код входа (например `join happy-tiger`).
4. В `.env` (или в Render Env Vars) заполните:
   - `TWILIO_ACCOUNT_SID=...`
   - `TWILIO_AUTH_TOKEN=...`
   - `TWILIO_WHATSAPP_NUMBER=whatsapp:+14155238886`
   - `TWILIO_SANDBOX_JOIN_CODE=happy-tiger`
5. Пропишите **When a message comes in**: `https://<ваш-домен-render>/webhook/twilio` (метод `HTTP POST`).
6. Для жюри дайте ссылку: `https://wa.me/14155238886?text=join%20happy-tiger`.

## Подключение Meta WhatsApp Cloud API (альтернатива)
1. Создайте приложение в `developers.facebook.com` → продукт **WhatsApp**.
2. В `.env` заполните `META_VERIFY_TOKEN`, `META_ACCESS_TOKEN`, `META_PHONE_NUMBER_ID`.
3. В **Webhook Configuration** укажите Callback URL `https://<ваш-домен>/webhook/meta`, Verify token = `META_VERIFY_TOKEN`, подпишитесь на поле `messages`.

## Деплой на Render / Railway
- В репозитории уже лежат `render.yaml`, `Dockerfile`, `Procfile`.
- На **Render**: New → Blueprint → подключите GitHub-репозиторий → заполните секреты (ключи **НЕ** коммитьте в Git!).
- Для защиты от засыпания добавьте ping в **UptimeRobot** на `https://<ваш-домен>/health` раз в 5 минут.

## Источники и библиотеки
- Данные: `MK_Family_menu_database.json` (открытое меню `aktobefood.kz` + часы `NAN Cakes&Bakes` из `2ГИС`, обновлено `2026-12-27`).
- Библиотеки: FastAPI, SQLite FTS5, RapidFuzz, OpenAI SDK, Twilio REST/TwiML, httpx, Pydantic v2.
