# Auto-Scrapper

Автоматизований скрапер для збору інформації про компанії з пошукових результатів.

## Функціональність

1. **Генерація запитів** - використовує LLM для розширення користувацького запиту в множину пошукових запитів
2. **Пошук** - знаходить релевантні веб-сайти через Serper API (Google Search)
3. **Аналіз сайтів** - визначає чи це сайт компанії чи рейтинговий сайт
4. **Скрапінг** - витягує контактну інформацію компаній
5. **Дедуплікація** - видаляє дублікати за hash компанії
6. **Збереження** - періодично зберігає результати в JSON файли
7. **MongoDB** - опціонально зберігає дані в MongoDB для кращого управління

## Структура результату

Кожна компанія містить:
- `company` - назва компанії
- `website` - веб-сайт
- `phone` - телефон
- `address` - адреса
- `linkedin` - LinkedIn профіль

## Встановлення

### Локальне встановлення

```bash
# Встановити залежності
pip install -r requirements.txt

# Створити .env файл з API ключами
cp .env.example .env
# Додати ваші API ключі до .env
```

### Docker встановлення (рекомендовано)

```bash
# Ініціалізація (створює .env, збирає образ, запускає сервіси)
make init

# Або ручна установка:
cp .env.example .env
# Відредагувати .env з вашими API ключами
docker-compose up -d
```

## Налаштування

Створіть `.env` файл з наступними змінними:

```
OPENAI_API_KEY=your_openai_api_key
SERPER_API_KEY=your_serper_api_key
```

## Використання

### Docker (рекомендовано)

```bash
# Базове скрапування
make scrape

# Кастомний запит
make scrape-custom QUERY="plumbing contractors Dallas" LOCATION="Dallas, TX" QUERIES=10 RESULTS=20

# Показати статистику MongoDB
make stats

# Експорт даних
make export
make export-location LOCATION="Texas"

# Показати локації і запити
make locations
make queries

# MongoDB веб-інтерфейс
make mongo-ui

# Логи
make logs
make logs-app
make logs-db

# Оболонка контейнера
make shell
```

### Локально

```bash
# Базове використання
python run_pipeline.py "roofing contractors in Texas"

# З MongoDB
python run_pipeline.py "roofing contractors in Texas" --enable-mongodb

# З додатковими параметрами
python run_pipeline.py "roofing contractors in Texas" \
    --num-queries 10 \
    --max-results 15 \
    --max-pages 2 \
    --batch-size 50 \
    --enable-mongodb

# Продовжити з існуючих результатів
python run_pipeline.py "roofing contractors in Texas" \
    --continue-from output/companies_final_20240101_120000.json \
    --enable-mongodb
```

## Параметри

- `--num-queries` - кількість згенерованих пошукових запитів (за замовчуванням: 5)
- `--max-results` - максимальна кількість результатів на запит (за замовчуванням: 10)
- `--max-pages` - максимальна кількість сторінок для пошуку (за замовчуванням: 1)
- `--batch-size` - розмір батча для збереження (за замовчуванням: 25)
- `--output-dir` - директорія для збереження результатів (за замовчуванням: output)
- `--model` - LLM модель для використання (за замовчуванням: gpt-4o-mini)
- `--continue-from` - продовжити з існуючого файлу результатів

## Результати

Пайплайн зберігає:

1. **Батч файли** - `companies_batch_XXX_timestamp.json` - проміжні результати
2. **Фінальний файл** - `companies_final_timestamp.json` - всі результати
3. **Статистика** - `pipeline_stats_timestamp.json` - статистика по запуску

## Архітектура

```
core/
├── configs.py          # Конфігурація
└── pipeline.py         # Основний пайплайн

modules/
├── query_generator/    # Генерація пошукових запитів
├── search/            # Пошукові движки
├── crawl/             # Веб-скрапінг
└── llm/               # LLM утиліти

utils/
└── logger.py          # Логування
```

## Особливості

- **Progress bars** - відображення прогресу з tqdm
- **Retry механізм** - автоматичні повторні спроби при помилках
- **Дедуплікація** - видалення дублікатів за hash
- **Батчове збереження** - періодичне збереження результатів
- **Resume функціональність** - можливість продовжити з існуючих результатів
