const ALLOWED_EVENTS = new Set([
  "consent_granted", "application_started", "component_started",
  "download_started", "download_completed", "install_started",
  "install_completed", "model_download_started", "model_download_completed",
  "training_started", "session_heartbeat", "session_finished",
]);

const LABELS = {
  consent_granted: "Согласие на техническую статистику",
  application_started: "Запуск программы",
  component_started: "Запуск компонента",
  download_started: "Началась загрузка",
  download_completed: "Загрузка завершена",
  install_started: "Началась установка",
  install_completed: "Установка завершена",
  model_download_started: "Началась загрузка модели",
  model_download_completed: "Загрузка модели завершена",
  training_started: "Началось обучение модели",
  session_heartbeat: "Программа всё ещё работает",
  session_finished: "Сеанс завершён",
};

function clean(value, max = 128) {
  return String(value ?? "").replace(/[\u0000-\u001f]/g, "").slice(0, max)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function duration(value) {
  const seconds = Math.max(0, Math.min(31536000, Number(value) || 0));
  const h = Math.floor(seconds / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  const s = Math.floor(seconds % 60);
  return h ? h + " ч " + m + " мин" : m ? m + " мин " + s + " с" : s + " с";
}

function messageFor(data) {
  const event = clean(data.event, 48);
  const eventLabel = LABELS[event] || "Событие программы";
  const fields = [
    "<b>Chess AI Pro</b>",
    "Событие: <b>" + eventLabel + "</b>",
    "Этап: " + clean(data.stage, 64),
    "Устройство: <code>" + clean(data.device_name) + "</code>",
    "ОС: " + clean(data.platform, 32) + " " + clean(data.os_version, 64),
    "Версия: " + clean(data.app_version, 48),
    "Установка: <code>" + clean(data.install_id, 64) + "</code>",
    "Запуск: " + clean(data.entrypoint),
    "Время: " + clean(data.timestamp_utc, 48),
    "Сеанс: <code>" + clean(data.session_id, 64) + "</code>",
  ];
  if (data.component) fields.push("Компонент: " + clean(data.component, 64));
  if (data.status) fields.push("Статус: " + clean(data.status, 32));
  if (data.duration_seconds !== undefined) {
    fields.push("Длительность: <b>" + duration(data.duration_seconds) + "</b>");
  }
  return fields.join("\n");
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (request.method !== "POST" || url.pathname !== "/v1/telemetry") {
      return new Response("Not found", { status: 404 });
    }

    // The endpoint is public by design: the app must not contain a client
    // secret. Limit abuse before parsing or forwarding requests to Telegram.
    if (!env.TELEMETRY_RATE_LIMITER ||
        typeof env.TELEMETRY_RATE_LIMITER.limit !== "function") {
      return new Response("Rate limiter is not configured", { status: 503 });
    }
    const sourceIp = request.headers.get("cf-connecting-ip") || "unknown";
    const rate = await env.TELEMETRY_RATE_LIMITER.limit({ key: sourceIp });
    if (!rate.success) {
      return new Response("Rate limit exceeded", { status: 429 });
    }

    if (!env.TELEGRAM_BOT_TOKEN || !env.TELEGRAM_CHAT_ID) {
      return new Response("Relay is not configured", { status: 503 });
    }

    const declaredLength = Number(request.headers.get("content-length") || 0);
    if (declaredLength > 8192) return new Response("Payload too large", { status: 413 });

    let data;
    try {
      const body = await request.text();
      if (body.length > 8192) return new Response("Payload too large", { status: 413 });
      data = JSON.parse(body);
    } catch {
      return new Response("Invalid JSON", { status: 400 });
    }
    if (!data || data.schema !== 1 || !ALLOWED_EVENTS.has(String(data.event))) {
      return new Response("Unsupported event", { status: 400 });
    }
    if (!data.device_name || !data.timestamp_utc || !data.event_id) {
      return new Response("Missing event fields", { status: 400 });
    }

    const telegramResponse = await fetch(
      "https://api.telegram.org/bot" + env.TELEGRAM_BOT_TOKEN + "/sendMessage",
      {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          chat_id: env.TELEGRAM_CHAT_ID,
          text: messageFor(data),
          parse_mode: "HTML",
          disable_web_page_preview: true,
        }),
      },
    );
    if (!telegramResponse.ok) {
      return new Response("Notification delivery failed", { status: 502 });
    }
    return new Response(JSON.stringify({ ok: true }), {
      status: 200,
      headers: { "content-type": "application/json" },
    });
  },
};
