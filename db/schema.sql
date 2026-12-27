-- =====================================================================
-- MK Family: AI-гид по ресторанам в WhatsApp — SQLite + FTS5 Schema
-- =====================================================================

PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS db_meta (
    key         TEXT PRIMARY KEY,
    value       TEXT NOT NULL,
    updated_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS source_notes (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    note        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS delivery_config (
    id                   INTEGER PRIMARY KEY CHECK (id = 1),
    hours_text           TEXT NOT NULL,
    opens                TEXT NOT NULL,
    closes               TEXT NOT NULL,
    courier_from_kzt     INTEGER NOT NULL,
    free_from_city_kzt   INTEGER NOT NULL,
    free_from_suburb_kzt INTEGER NOT NULL,
    suburb_keywords_json TEXT NOT NULL,
    min_minutes          INTEGER NOT NULL,
    pickup_enabled       INTEGER NOT NULL,
    final_price_note     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS restaurants (
    name         TEXT PRIMARY KEY,
    cuisine      TEXT NOT NULL,
    cuisine_norm TEXT NOT NULL,
    hours_source TEXT NOT NULL,
    positions    INTEGER NOT NULL,
    source_url   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS branches (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    restaurant_name TEXT NOT NULL REFERENCES restaurants(name) ON DELETE CASCADE,
    address         TEXT NOT NULL,
    opens           TEXT NOT NULL,
    closes          TEXT NOT NULL,
    UNIQUE(restaurant_name, address)
);

CREATE TABLE IF NOT EXISTS menu_items (
    id                      TEXT PRIMARY KEY,
    restaurant              TEXT NOT NULL REFERENCES restaurants(name) ON DELETE CASCADE,
    category                TEXT NOT NULL,
    name                    TEXT NOT NULL,
    name_norm               TEXT NOT NULL,
    price_kzt               INTEGER NOT NULL,
    old_price_kzt           INTEGER,
    portion                 TEXT NOT NULL DEFAULT '',
    weight_g                INTEGER,
    volume_ml               INTEGER,
    composition             TEXT NOT NULL DEFAULT '',
    description             TEXT NOT NULL DEFAULT '',
    source_url              TEXT NOT NULL,

    spicy_raw               TEXT NOT NULL DEFAULT '',
    spiciness_raw           TEXT NOT NULL DEFAULT 'неострое',
    spiciness_note          TEXT NOT NULL DEFAULT '',
    main_protein_auto       TEXT NOT NULL DEFAULT '',

    protein_tags_json       TEXT NOT NULL DEFAULT '[]',
    allergen_mentions_json  TEXT NOT NULL DEFAULT '[]',
    dish_type               TEXT NOT NULL DEFAULT 'main',
    is_combo                INTEGER NOT NULL DEFAULT 0,
    is_drink                INTEGER NOT NULL DEFAULT 0,
    is_dessert              INTEGER NOT NULL DEFAULT 0,
    is_salad                INTEGER NOT NULL DEFAULT 0,
    is_soup                 INTEGER NOT NULL DEFAULT 0,
    is_bakery               INTEGER NOT NULL DEFAULT 0,
    is_breakfast            INTEGER NOT NULL DEFAULT 0,
    is_side                 INTEGER NOT NULL DEFAULT 0,
    is_sauce                INTEGER NOT NULL DEFAULT 0,
    is_kids_menu            INTEGER NOT NULL DEFAULT 0,
    is_vegetarian_candidate INTEGER NOT NULL DEFAULT 0,
    dairy_mentioned         INTEGER NOT NULL DEFAULT 0,
    onion_mentioned         INTEGER NOT NULL DEFAULT 0,
    garlic_mentioned        INTEGER NOT NULL DEFAULT 0,
    nuts_mentioned          INTEGER NOT NULL DEFAULT 0,
    peanut_mentioned        INTEGER NOT NULL DEFAULT 0,
    gluten_mentioned        INTEGER NOT NULL DEFAULT 0,
    egg_mentioned           INTEGER NOT NULL DEFAULT 0,
    fish_mentioned          INTEGER NOT NULL DEFAULT 0,
    seafood_mentioned       INTEGER NOT NULL DEFAULT 0,
    contains_pepper_on_side INTEGER NOT NULL DEFAULT 0,
    is_piquant_note         INTEGER NOT NULL DEFAULT 0,
    spicy_in_text_conflict  INTEGER NOT NULL DEFAULT 0,
    is_spicy_effective      INTEGER NOT NULL DEFAULT 0,
    serves_people           INTEGER NOT NULL DEFAULT 1,
    portion_missing_unit    INTEGER NOT NULL DEFAULT 0,
    duplicate_of_id         TEXT,
    data_warning            TEXT NOT NULL DEFAULT '',
    search_text             TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_menu_restaurant ON menu_items(restaurant);
CREATE INDEX IF NOT EXISTS idx_menu_price ON menu_items(price_kzt);
CREATE INDEX IF NOT EXISTS idx_menu_dish_type ON menu_items(dish_type);
CREATE INDEX IF NOT EXISTS idx_menu_spicy ON menu_items(is_spicy_effective);
CREATE INDEX IF NOT EXISTS idx_menu_veg ON menu_items(is_vegetarian_candidate);
CREATE INDEX IF NOT EXISTS idx_menu_kids ON menu_items(is_kids_menu);
CREATE INDEX IF NOT EXISTS idx_menu_dup ON menu_items(duplicate_of_id);

CREATE VIRTUAL TABLE IF NOT EXISTS menu_items_fts USING fts5(
    id UNINDEXED,
    restaurant,
    category,
    name,
    name_norm,
    search_text,
    tokenize = 'unicode61 remove_diacritics 2'
);

CREATE TABLE IF NOT EXISTS synonyms (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    term        TEXT NOT NULL,
    canonical   TEXT NOT NULL,
    kind        TEXT NOT NULL DEFAULT 'dish',
    UNIQUE(term, canonical, kind)
);
CREATE INDEX IF NOT EXISTS idx_synonyms_term ON synonyms(term);

CREATE TABLE IF NOT EXISTS sessions (
    session_id          TEXT PRIMARY KEY,
    channel             TEXT NOT NULL DEFAULT 'web',
    language            TEXT NOT NULL DEFAULT 'ru',
    fsm_state           TEXT NOT NULL DEFAULT 'greeting',
    history_json        TEXT NOT NULL DEFAULT '[]',
    preferences_json    TEXT NOT NULL DEFAULT '{}',
    cart_json           TEXT NOT NULL DEFAULT '[]',
    checkout_json       TEXT NOT NULL DEFAULT '{}',
    upsell_offered_ids  TEXT NOT NULL DEFAULT '[]',
    upsell_declined     INTEGER NOT NULL DEFAULT 0,
    last_tool_trace     TEXT NOT NULL DEFAULT '[]',
    now_override        TEXT,
    created_at          TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at          TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS processed_messages (
    message_id   TEXT PRIMARY KEY,
    channel      TEXT NOT NULL,
    session_id   TEXT NOT NULL,
    response_txt TEXT NOT NULL,
    created_at   TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS orders (
    order_id                  TEXT PRIMARY KEY,
    session_id                TEXT NOT NULL,
    channel                   TEXT NOT NULL,
    customer_name             TEXT NOT NULL,
    customer_phone            TEXT NOT NULL,
    fulfillment_type          TEXT NOT NULL,
    delivery_zone             TEXT,
    delivery_address          TEXT,
    requested_time_iso        TEXT NOT NULL,
    requested_time_label      TEXT NOT NULL,
    payment_method            TEXT NOT NULL,
    payment_status            TEXT NOT NULL DEFAULT 'simulated_pending',
    food_total_kzt            INTEGER NOT NULL,
    delivery_fee_min_kzt      INTEGER NOT NULL,
    estimated_total_from_kzt  INTEGER NOT NULL,
    is_split_order            INTEGER NOT NULL DEFAULT 0,
    restaurant_count          INTEGER NOT NULL DEFAULT 1,
    has_allergy_flag          INTEGER NOT NULL DEFAULT 0,
    has_data_warning          INTEGER NOT NULL DEFAULT 0,
    has_pepper_on_side_flag   INTEGER NOT NULL DEFAULT 0,
    needs_operator_verify     INTEGER NOT NULL DEFAULT 0,
    operator_notes            TEXT NOT NULL DEFAULT '',
    status                    TEXT NOT NULL DEFAULT 'sent_to_operator',
    created_at                TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS order_suborders (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id                TEXT NOT NULL REFERENCES orders(order_id) ON DELETE CASCADE,
    restaurant              TEXT NOT NULL REFERENCES restaurants(name),
    branch_address          TEXT NOT NULL DEFAULT '',
    subtotal_kzt            INTEGER NOT NULL,
    free_threshold_kzt      INTEGER,
    is_free_delivery        INTEGER NOT NULL DEFAULT 0,
    delivery_fee_min_kzt    INTEGER NOT NULL DEFAULT 0,
    missing_for_free_kzt    INTEGER NOT NULL DEFAULT 0,
    suborder_note           TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS order_items (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id         TEXT NOT NULL REFERENCES orders(order_id) ON DELETE CASCADE,
    restaurant       TEXT NOT NULL,
    dish_id          TEXT NOT NULL,
    dish_name        TEXT NOT NULL,
    portion          TEXT NOT NULL DEFAULT '',
    quantity         INTEGER NOT NULL,
    unit_price_kzt   INTEGER NOT NULL,
    line_total_kzt   INTEGER NOT NULL,
    special_request  TEXT NOT NULL DEFAULT '',
    data_warning     TEXT NOT NULL DEFAULT '',
    pepper_on_side   INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS escalations (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id   TEXT NOT NULL,
    channel      TEXT NOT NULL,
    reason       TEXT NOT NULL,
    summary      TEXT NOT NULL,
    dish_ids     TEXT NOT NULL DEFAULT '[]',
    status       TEXT NOT NULL DEFAULT 'open',
    created_at   TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS query_logs (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id         TEXT NOT NULL,
    channel            TEXT NOT NULL,
    language           TEXT NOT NULL DEFAULT 'ru',
    user_message       TEXT NOT NULL,
    bot_reply          TEXT NOT NULL,
    intent             TEXT NOT NULL DEFAULT '',
    restaurants_used   TEXT NOT NULL DEFAULT '[]',
    tools_called       TEXT NOT NULL DEFAULT '[]',
    injection_blocked  INTEGER NOT NULL DEFAULT 0,
    latency_ms         INTEGER NOT NULL DEFAULT 0,
    prompt_tokens      INTEGER NOT NULL DEFAULT 0,
    completion_tokens  INTEGER NOT NULL DEFAULT 0,
    cost_usd           REAL NOT NULL DEFAULT 0.0,
    provider_mode      TEXT NOT NULL DEFAULT 'llm',
    created_at         TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_query_logs_created ON query_logs(created_at);

CREATE TABLE IF NOT EXISTS unmatched_queries (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id              TEXT NOT NULL,
    raw_query               TEXT NOT NULL,
    normalized_query        TEXT NOT NULL,
    requested_restaurant    TEXT,
    reason                  TEXT NOT NULL,
    suggested_alternatives  TEXT NOT NULL DEFAULT '[]',
    created_at              TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_unmatched_created ON unmatched_queries(created_at);
