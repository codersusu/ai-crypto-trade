"""One-way Telegram Bot API sender. Credentials are worker-only."""

import os
import re
from datetime import datetime
from urllib.parse import urlparse

import httpx

from . import UTC


def telegram():
    token, chat = os.getenv("TELEGRAM_BOT_TOKEN", ""), os.getenv("TELEGRAM_CHAT_ID", "")
    if re.fullmatch(r"[0-9]{5,16}:[a-zA-Z0-9_-]{20,100}", token) and re.fullmatch(
        r"-?[0-9]{4,24}", chat
    ):
        return token, chat
    return None


def heartbeat_url():
    value = os.getenv("HEALTHCHECKS_URL", "")
    u = urlparse(value)
    if (
        u.scheme == "https"
        and u.hostname in ("hc-ping.com", "healthchecks.io")
        and not u.username
        and not u.password
        and not u.query
        and len(u.path) > 16
    ):
        return value
    return None


async def deliver(db, http, now):
    cfg = telegram()
    if not cfg:
        return
    token, chat = cfg
    link = os.getenv("DASHBOARD_ORIGIN", "").rstrip("/")
    if not re.fullmatch(r"https://[A-Za-z0-9.-]+", link):
        link = ""
    for i, created, body, attempts in db.pending(now):
        stamp = datetime.fromtimestamp(created, UTC).strftime("%Y-%m-%d %H:%M")
        text = f"模拟 · {db.run} · #{i}\n{body}\n{stamp} UTC"
        if link:
            text += "\n" + link
        ok = False
        backoff = min(3600, 15 * 2 ** min(8, attempts))
        try:
            r = await http.post(
                "https://api.telegram.org/bot" + token + "/sendMessage",
                json={
                    "chat_id": chat,
                    "text": text[:4000],
                    "link_preview_options": {"is_disabled": True},
                    "protect_content": True,
                },
            )
            z = r.json()
            ok = r.status_code == 200 and z.get("ok") is True
            if r.status_code == 429:
                backoff = max(backoff, int(z.get("parameters", {}).get("retry_after", 60)))
        except (httpx.HTTPError, ValueError, TypeError, AttributeError):
            # Telegram credentials are part of the URL. Never log the exception.
            pass
        with db.atomic():
            db.delivery(i, ok, now, backoff)
        if not ok:
            break
        # Avoid per-chat bursts, even after an outage.
        return


async def ping(http):
    if url := heartbeat_url():
        try:
            resp = await http.get(url)
            return resp.status_code == 200
        except httpx.HTTPError:
            pass
    return False
