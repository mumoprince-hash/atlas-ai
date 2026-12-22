"""Outbound notifications for new ideas and filled orders.

Three channels, all opt-in through environment variables:

- ``ATLAS_WEBHOOK_URL`` - JSON ``POST`` of the event payload
- ``ATLAS_TELEGRAM_BOT_TOKEN`` + ``ATLAS_TELEGRAM_CHAT_ID`` - Telegram message
- ``ATLAS_SMTP_HOST`` (+ ``ATLAS_SMTP_PORT``, ``ATLAS_SMTP_USER``,
  ``ATLAS_SMTP_PASSWORD``, ``ATLAS_SMTP_FROM``, ``ATLAS_NOTIFY_EMAIL_TO``) - email

Rules
-----
- **Nothing is configured by default.** :func:`status` says exactly which channels
  are ready and which are missing a variable; it never echoes a secret.
- **Delivery never blocks trading.** Every send is best-effort and returns a
  per-channel result; a dead webhook must not stop a demo fill.
- **No retry storms.** One attempt per channel per event, with a short timeout.
"""
from __future__ import annotations

import json
import os
import smtplib
import ssl
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from email.message import EmailMessage
from typing import Any
from urllib import request as urlrequest

WEBHOOK_URL_ENV = "ATLAS_WEBHOOK_URL"
TELEGRAM_TOKEN_ENV = "ATLAS_TELEGRAM_BOT_TOKEN"
TELEGRAM_CHAT_ENV = "ATLAS_TELEGRAM_CHAT_ID"
SMTP_HOST_ENV = "ATLAS_SMTP_HOST"
SMTP_PORT_ENV = "ATLAS_SMTP_PORT"
SMTP_USER_ENV = "ATLAS_SMTP_USER"
SMTP_PASSWORD_ENV = "ATLAS_SMTP_PASSWORD"
SMTP_FROM_ENV = "ATLAS_SMTP_FROM"
SMTP_TO_ENV = "ATLAS_NOTIFY_EMAIL_TO"
TIMEOUT_SECONDS = 10.0


@dataclass(frozen=True)
class ChannelStatus:
    channel: str
    configured: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {"channel": self.channel, "configured": self.configured, "detail": self.detail}


def _env(name: str) -> str | None:
    value = os.environ.get(name)
    return value.strip() if value and value.strip() else None


def _mask(value: str | None) -> str:
    if not value:
        return "not set"
    return f"set ({len(value)} chars)"


def status() -> dict[str, Any]:
    """Which channels can deliver right now, and what is missing."""
    webhook = _env(WEBHOOK_URL_ENV)
    token = _env(TELEGRAM_TOKEN_ENV)
    chat = _env(TELEGRAM_CHAT_ENV)
    host = _env(SMTP_HOST_ENV)
    to = _env(SMTP_TO_ENV)
    sender = _env(SMTP_FROM_ENV) or _env(SMTP_USER_ENV)

    channels = [
        ChannelStatus(
            "webhook",
            bool(webhook),
            f"{WEBHOOK_URL_ENV} {_mask(webhook)}",
        ),
        ChannelStatus(
            "telegram",
            bool(token and chat),
            f"{TELEGRAM_TOKEN_ENV} {_mask(token)}, {TELEGRAM_CHAT_ENV} {_mask(chat)}",
        ),
        ChannelStatus(
            "email",
            bool(host and to and sender),
            (
                f"{SMTP_HOST_ENV} {_mask(host)}, {SMTP_TO_ENV} {_mask(to)}, "
                f"sender {_mask(sender)}"
            ),
        ),
    ]
    configured = [c for c in channels if c.configured]
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "configured_channels": [c.channel for c in configured],
        "configured_count": len(configured),
        "channels": [c.to_dict() for c in channels],
        "note": (
            "No notification channel is configured; ideas and fills stay in the app."
            if not configured
            else "Configured channels receive new high-confidence ideas and demo fills."
        ),
    }


def _post_json(url: str, payload: dict[str, Any]) -> None:
    body = json.dumps(payload, default=str).encode("utf-8")
    req = urlrequest.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urlrequest.urlopen(req, timeout=TIMEOUT_SECONDS) as response:  # noqa: S310 - operator-supplied URL
        response.read(1024)


def _send_webhook(subject: str, message: str, payload: dict[str, Any]) -> None:
    url = _env(WEBHOOK_URL_ENV)
    if not url:
        raise RuntimeError("webhook not configured")
    _post_json(url, {"subject": subject, "message": message, **payload})


def _send_telegram(subject: str, message: str, payload: dict[str, Any]) -> None:
    token = _env(TELEGRAM_TOKEN_ENV)
    chat = _env(TELEGRAM_CHAT_ENV)
    if not token or not chat:
        raise RuntimeError("telegram not configured")
    _post_json(
        f"https://api.telegram.org/bot{token}/sendMessage",
        {"chat_id": chat, "text": f"{subject}\n{message}"},
    )


def _send_email(subject: str, message: str, payload: dict[str, Any]) -> None:
    host = _env(SMTP_HOST_ENV)
    to = _env(SMTP_TO_ENV)
    sender = _env(SMTP_FROM_ENV) or _env(SMTP_USER_ENV)
    if not host or not to or not sender:
        raise RuntimeError("email not configured")
    port = int(_env(SMTP_PORT_ENV) or 587)
    user = _env(SMTP_USER_ENV)
    password = _env(SMTP_PASSWORD_ENV)

    mail = EmailMessage()
    mail["Subject"] = subject
    mail["From"] = sender
    mail["To"] = to
    mail.set_content(message)

    if port == 465:
        with smtplib.SMTP_SSL(host, port, timeout=TIMEOUT_SECONDS) as smtp:
            if user and password:
                smtp.login(user, password)
            smtp.send_message(mail)
        return
    with smtplib.SMTP(host, port, timeout=TIMEOUT_SECONDS) as smtp:
        smtp.ehlo()
        if smtp.has_extn("starttls"):
            smtp.starttls(context=ssl.create_default_context())
            smtp.ehlo()
        if user and password:
            smtp.login(user, password)
        smtp.send_message(mail)


_SENDERS = {
    "webhook": _send_webhook,
    "telegram": _send_telegram,
    "email": _send_email,
}

_LOCK = threading.Lock()
_LAST_SENT: dict[str, str] = {}


def send(
    event: str,
    subject: str,
    message: str,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deliver one event to every configured channel. Never raises."""
    payload = dict(payload or {})
    current = status()
    ready = set(current["configured_channels"])
    delivered: list[str] = []
    failed: list[dict[str, str]] = []
    for channel, sender in _SENDERS.items():
        if channel not in ready:
            continue
        try:
            sender(subject, message, payload)
            delivered.append(channel)
        except Exception as exc:  # noqa: BLE001 - delivery is best effort
            failed.append({"channel": channel, "reason": f"{type(exc).__name__}: {exc}"[:200]})
    if delivered:
        with _LOCK:
            _LAST_SENT[event] = datetime.now(UTC).isoformat()
    return {
        "event": event,
        "attempted": sorted(ready),
        "delivered": delivered,
        "failed": failed,
        "configured_count": current["configured_count"],
        "detail": (
            "no notification channel is configured"
            if not ready
            else None
        ),
    }


def _idea_key(idea: dict[str, Any]) -> str:
    return "|".join(
        [
            str(idea.get("symbol")),
            str(idea.get("side")),
            str(idea.get("decision_candle_timestamp")),
        ]
    )


def notify_ideas(
    ideas: list[dict[str, Any]],
    *,
    min_confidence: float = 0.30,
    max_items: int = 5,
) -> dict[str, Any]:
    """Send one digest for new high-confidence ideas (deduplicated per candle)."""
    qualified = [
        idea
        for idea in ideas
        if idea.get("actionable") and float(idea.get("confidence") or 0.0) >= min_confidence
    ]
    with _LOCK:
        fresh = [idea for idea in qualified if _idea_key(idea) not in _LAST_SENT]
    if not fresh:
        return {
            "event": "ideas",
            "attempted": [],
            "delivered": [],
            "failed": [],
            "configured_count": status()["configured_count"],
            "skipped": len(qualified),
            "reason": (
                "no new idea cleared the confidence floor"
                if not qualified
                else "every qualifying idea was already notified"
            ),
            "items": 0,
        }
    fresh.sort(key=lambda idea: -float(idea.get("confidence") or 0.0))
    chosen = fresh[:max_items]
    lines = [
        f"{idea['symbol']} {str(idea['side']).upper()} @ {idea.get('last_price')} "
        f"(confidence {float(idea.get('confidence') or 0) * 100:.1f}%, "
        f"{idea.get('timeframe')} confirmed by "
        f"{(idea.get('confluence') or {}).get('timeframe') or 'n/a'})"
        for idea in chosen
    ]
    subject = f"ATLAS: {len(chosen)} new actionable idea{'s' if len(chosen) != 1 else ''}"
    result = send(
        "ideas",
        subject,
        "\n".join(lines),
        {"ideas": chosen, "count": len(chosen)},
    )
    if result["delivered"]:
        with _LOCK:
            for idea in chosen:
                _LAST_SENT[_idea_key(idea)] = datetime.now(UTC).isoformat()
    result["items"] = len(chosen)
    return result


def notify_fill(fill: dict[str, Any]) -> dict[str, Any]:
    """Announce a demo fill or an auto-executed alert."""
    symbol = fill.get("symbol") or "?"
    side = str(fill.get("side") or "").upper()
    quantity = fill.get("quantity")
    price = fill.get("average_fill_price") or fill.get("entry_price")
    subject = f"ATLAS fill: {side} {symbol}"
    message = (
        f"{side} {quantity} {symbol} @ {price}\n"
        f"account: {fill.get('account_id')}\n"
        f"reason: {fill.get('reason')}"
    )
    return send("fill", subject, message, {"fill": fill})


def last_sent() -> dict[str, str]:
    with _LOCK:
        return dict(_LAST_SENT)


def reset_state() -> None:
    with _LOCK:
        _LAST_SENT.clear()
