# Telegram-уведомления Chess AI Pro

## Как устроена защита Bot Token

Программа НЕ содержит Telegram Bot Token. В ней находится только адрес HTTPS-посредника: CHESSNNUE_TELEMETRY_URL.

Посредник разворачивается отдельно как Cloudflare Worker. Только Worker хранит:
- TELEGRAM_BOT_TOKEN
- TELEGRAM_CHAT_ID

Клиент не получает эти значения в ответах API. Worker не принимает произвольный chat_id, а отправляет уведомления только в заранее заданный чат владельца.

## Развёртывание Worker

1. Создай Worker в Cloudflare или используй Wrangler из этой папки.
2. Выполни в каталоге telemetry/cloudflare:

    npm install -g wrangler
    wrangler login
    wrangler secret put TELEGRAM_BOT_TOKEN
    wrangler secret put TELEGRAM_CHAT_ID
    wrangler deploy

3. При запросе TELEGRAM_BOT_TOKEN вставь токен от BotFather. При запросе TELEGRAM_CHAT_ID вставь ID личного чата или закрытой группы, куда должны приходить отчёты.
4. После deploy Cloudflare покажет URL вида:
   https://chess-ai-pro-telegram-relay.<account>.workers.dev

НЕ помещай Bot Token в репозиторий, .env приложения, BAT-файлы, конфигурацию клиента или EXE. Если токен когда-либо уже попадал в исходники или публичный архив, отзови его через BotFather и создай новый.

## Подключение приложения

В PowerShell от имени пользователя Windows:

    setx CHESSNNUE_TELEMETRY_URL "https://chess-ai-pro-telegram-relay.<account>.workers.dev/v1/telemetry"

Закрой и заново открой программу/терминал после setx.

Управление согласием:

    setx CHESSNNUE_TELEMETRY_CONSENT "1"  # включить после согласия
    setx CHESSNNUE_TELEMETRY_CONSENT "0"  # отключить

При первом интерактивном запуске программа также покажет окно согласия. Отказ не блокирует запуск и не отправляет события.

## Что отправляется

Только технические события жизненного цикла:
- запуск программы и имя точки входа;
- начало/завершение загрузки и установки зависимостей/моделей;
- периодический сигнал, что сеанс ещё активен;
- время завершения и длительность сеанса.

Событие содержит имя устройства Windows, тип/версию ОС, версию приложения, UTC-время и случайный ID установки/сеанса. Не отправляются имя пользователя, IP, файлы, пути к файлам, партии, ходы, пароли или содержимое компьютера.

## Защита публичного endpoint

URL Worker неизбежно доступен в клиентском приложении, поэтому он не является секретом. Настрой Cloudflare Rate Limiting/WAF для пути /v1/telemetry (например, ограничение частоты на IP), чтобы посторонние не могли заспамить чат. Worker дополнительно ограничивает размер тела, имена событий и поля сообщения. Telegram Bot Token при этом остаётся серверным секретом.
