"""Whop trading routes: signup, funding, markets, orders and cancellations.

Every Whop call is made server-side with the platform's Account API key.
A signed-in user can only ever address the subaccount mapped to their own
identity; account_id is never accepted from the browser.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from pydantic import BaseModel

from atlas.application.auth import (
    AuthenticatedUser,
    get_current_user,
    supabase_auth_enabled,
)
from atlas.application.whop_client import (
    WhopAccountStore,
    WhopAPIError,
    WhopClient,
    WhopConfigurationError,
    external_id_for_owner,
    new_idempotency_key,
    whop_account_store,
    whop_api_version_date,
    whop_base_url,
    whop_environment,
    whop_platform_account_id,
)

router = APIRouter(prefix="/whop", tags=["whop-trading"])
CurrentUserDep = Depends(get_current_user)

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
OWNER_KEY_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")
TERMINAL_STATUSES = {"completed", "failed", "in_review"}


class WhopSignupRequest(BaseModel):
    # Optional when the caller is authenticated or sends X-Whop-Email: a user
    # who is already inside ATLAS can be provisioned from their account email.
    email: str | None = None
    title: str | None = None


class WhopDepositRequest(BaseModel):
    amount: float | None = None
    currency: Literal["usd", "cad", "mxn"] | None = None


class WhopTradeRequest(BaseModel):
    type: Literal["order", "close", "deposit", "withdraw"] = "order"
    instrument_type: Literal["perpetual", "spot"] | None = None
    market: str | None = None
    side: Literal["buy", "sell"] | None = None
    order_type: Literal["market", "limit", "take_profit", "stop_loss"] | None = None
    size: str | int | float | None = None
    notional: str | int | float | None = None
    price: str | int | float | None = None
    trigger_price: str | int | float | None = None
    leverage: int | None = None
    reduce_only: bool | None = None
    time_in_force: Literal["good_til_canceled", "add_liquidity_only", "immediate_or_cancel"] | None = None
    slippage_bps: int | None = None
    client_order_id: str | None = None
    amount: str | int | float | None = None
    stop_loss: dict[str, Any] | None = None
    take_profit: dict[str, Any] | None = None


def _client() -> WhopClient:
    return WhopClient()


def _store() -> WhopAccountStore:
    return whop_account_store()


def _owner_key(request: Request, user: AuthenticatedUser | None) -> str:
    """Resolve the caller's local owner key without ever trusting arbitrary IDs.

    With Supabase auth enabled, the authenticated user ID is authoritative.
    In local/auth-disabled mode, the frontend stores a stable owner key and
    sends it in X-Whop-Owner so multi-user signups remain separable.
    """
    if supabase_auth_enabled():
        if user is None or not user.id:
            raise HTTPException(status_code=401, detail="Sign in to access your Whop trading account")
        return user.id

    header = request.headers.get("x-whop-owner", "").strip()
    if not header:
        return "local"
    if not OWNER_KEY_RE.match(header):
        raise HTTPException(status_code=400, detail="Invalid X-Whop-Owner header")
    return header


def _require_mapping(store: WhopAccountStore, owner_key: str) -> dict[str, Any]:
    mapping = store.get(owner_key, whop_environment())
    if mapping is None:
        raise HTTPException(
            status_code=404,
            detail="No Whop subaccount yet. Complete Whop signup first.",
        )
    return mapping


def _request_email(request: Request, user: AuthenticatedUser | None) -> str | None:
    """Resolve a deliverable email for auto-provisioning a Whop subaccount."""
    if supabase_auth_enabled():
        email = (user.email if user else None) or ""
    else:
        email = request.headers.get("x-whop-email", "")
    email = email.strip().lower()
    return email if EMAIL_RE.match(email) else None


def _request_title(request: Request) -> str | None:
    return request.headers.get("x-whop-title", "").strip()[:120] or None


async def ensure_whop_mapping(
    request: Request,
    user: AuthenticatedUser | None,
    *,
    email: str | None = None,
    title: str | None = None,
) -> dict[str, Any]:
    """Return the caller's Whop subaccount mapping, creating it on first use.

    This is what lets a user who registered and is already inside ATLAS start
    trading without a separate signup detour: the first Whop-scoped action
    provisions their subaccount from their account email, bound server-side to
    their identity (Supabase user ID, or the stable local owner key).
    """
    owner_key = _owner_key(request, user)
    environment = whop_environment()
    store = _store()
    existing = store.get(owner_key, environment)
    if existing is not None:
        return existing
    resolved_email = (email or "").strip().lower() or _request_email(request, user)
    if not resolved_email or not EMAIL_RE.match(resolved_email):
        raise HTTPException(
            status_code=400,
            detail="No Whop trading account yet. Enter your account email in Trade Desk or Portfolio to create one.",
        )
    # With Supabase auth, the email is verified by the auth provider: claim an
    # existing subaccount created for that email (e.g. pre-provisioned via API)
    # instead of asking Whop to create a duplicate account for the same person.
    if supabase_auth_enabled():
        claimed = store.get_by_email(resolved_email, environment)
        if claimed is not None:
            return store.upsert(
                owner_key=owner_key,
                email=claimed["email"],
                external_id=claimed["external_id"],
                account_id=claimed["account_id"],
                environment=environment,
                title=claimed.get("title"),
            )
    resolved_title = (title or _request_title(request) or "").strip() or None
    client = _client()
    external_id = external_id_for_owner(owner_key)
    try:
        created = await client.create_account(
            email=resolved_email,
            external_id=external_id,
            title=resolved_title,
            metadata={"platform": "atlas", "environment": environment},
        )
    except WhopConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except WhopAPIError as exc:
        raise _whop_error(exc) from exc
    account_id = created.get("id")
    if not account_id:
        raise HTTPException(status_code=502, detail="Whop did not return an account ID")
    return store.upsert(
        owner_key=owner_key,
        email=resolved_email,
        external_id=external_id,
        account_id=account_id,
        environment=environment,
        title=resolved_title,
    )


def whop_readiness(payload: dict[str, Any]) -> dict[str, Any]:
    """Turn Whop account state into an explicit in-app onboarding checklist."""
    summary = payload.get("summary") or {}
    try:
        equity = float(summary.get("equity") or 0)
    except (TypeError, ValueError):
        equity = 0.0
    actions = summary.get("required_actions") or []
    verify = next(
        (a for a in actions if a.get("action") == "verify_identity" and a.get("status") == "required"),
        None,
    )
    has_account = bool(payload.get("has_account"))
    verification_required = verify is not None
    funded = equity > 0
    return {
        "has_account": has_account,
        "equity": equity,
        "funded": funded,
        "verification_required": verification_required,
        "verification_url": verify.get("cta") if isinstance(verify, dict) else None,
        "ready_to_trade": has_account and funded and not verification_required,
        "steps": [
            {"key": "account", "label": "Create your Whop trading subaccount", "done": has_account},
            {
                "key": "verify",
                "label": "Verify identity on Whop",
                "done": not verification_required,
                "cta": verify.get("cta") if isinstance(verify, dict) else None,
            },
            {"key": "fund", "label": "Deposit funds into your Whop wallet", "done": funded},
            {"key": "trade", "label": "Place orders from the Trade Desk", "done": False},
        ],
    }


async def _recreate_missing_account(
    client: WhopClient,
    store: WhopAccountStore,
    mapping: dict[str, Any],
) -> dict[str, Any]:
    """Recreate a subaccount if the one in our local mapping was deleted on Whop."""
    fresh = await client.create_account(
        email=mapping["email"],
        external_id=mapping["external_id"],
        title=mapping.get("title"),
        metadata={"platform": "atlas", "environment": whop_environment()},
    )
    account_id = fresh.get("id")
    if not account_id:
        raise HTTPException(status_code=502, detail="Whop did not return an account ID")
    return store.upsert(
        owner_key=mapping["owner_key"],
        email=mapping["email"],
        external_id=mapping["external_id"],
        account_id=account_id,
        environment=whop_environment(),
        title=mapping.get("title"),
    )


def _is_missing_account_error(exc: WhopAPIError) -> bool:
    if exc.status_code != 404:
        return False
    text = f"{exc.code or ''} {exc.message or ''}".lower()
    return "account" in text


def _whop_error(exc: WhopAPIError) -> HTTPException:
    detail = exc.message
    if exc.status_code == 403 and not detail.strip():
        detail = (
            "Whop blocked this live request (403). Complete identity verification and "
            "fund your Whop subaccount before live trading; if you already did both, "
            "check that your API key has crypto_wallet:trade permission."
        )
    if exc.code:
        detail = f"{detail} ({exc.code})"
    return HTTPException(status_code=exc.status_code, detail=detail)


def _decimal_str(value: str | float, field: str, *, allow_zero: bool = False) -> str:
    try:
        dec = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise HTTPException(status_code=400, detail=f"{field} must be a decimal number") from None
    if not dec.is_finite() or (dec <= 0 if not allow_zero else dec < 0):
        raise HTTPException(status_code=400, detail=f"{field} must be positive")
    # Whop expects decimal strings, not JSON numbers or scientific notation.
    return format(dec, "f")


def _money_amount(value: Any) -> float | None:
    """Parse a Whop Money object ({amount, currency, ...}) or decimal string."""
    if isinstance(value, dict):
        value = value.get("amount")
    if value is None or value == "":
        return None
    try:
        return float(str(value))
    except (TypeError, ValueError):
        return None


def whop_account_summary(account: dict[str, Any]) -> dict[str, Any]:
    """Normalize a Whop account (with include_trading) into ATLAS dashboard fields.

    Whop exposes real equity/margin and open perpetual positions under
    ``trading_account.hyperliquid`` and spot holdings under ``trading_account.spot``.
    """
    if not isinstance(account, dict):
        return {}
    # Whop's Current API returns the trading wallet under "trading" on account
    # reads; "trading_account" is kept as a compatibility alias for fixtures.
    trading = account.get("trading") or account.get("trading_account") or {}
    hyperliquid = trading.get("hyperliquid") or {}
    margin = hyperliquid.get("margin_summary") or {}
    spot = trading.get("spot") or {}
    positions = []
    for p in hyperliquid.get("positions") or []:
        if not isinstance(p, dict):
            continue
        positions.append(
            {
                "position_id": p.get("id"),
                "symbol": p.get("market"),
                "side": p.get("side"),
                "quantity": p.get("size"),
                "entry_price": _money_amount(p.get("entry_price")),
                "position_value": _money_amount(p.get("position_value")),
                "unrealized_pnl": _money_amount(p.get("unrealized_pnl")),
            }
        )
    wallet_balance = _money_amount(account.get("total_usd"))
    equity = _money_amount(margin.get("account_value"))
    if equity is None:
        # Before the first trade, equity sits in the Whop wallet rather than the
        # Hyperliquid margin summary; Whop bridges it when an order is placed.
        equity = wallet_balance
    return {
        "account_id": account.get("id"),
        "email": account.get("email"),
        "title": account.get("title"),
        "equity": equity,
        "wallet_balance": wallet_balance,
        "withdrawable": _money_amount(margin.get("withdrawable")),
        "margin_used": _money_amount(margin.get("total_margin_used")),
        "position_notional": _money_amount(margin.get("total_position_notional")),
        "depositable": _money_amount(hyperliquid.get("depositable")),
        "positions": positions,
        "spot_holdings": spot.get("holdings") or [],
        "trading_provider": trading.get("provider"),
        "wallet_id": trading.get("id"),
        "capabilities": account.get("capabilities") or {},
        "required_actions": [
            {
                "action": a.get("action"),
                "status": a.get("status"),
                "title": a.get("title"),
                "cta": a.get("cta"),
            }
            for a in (account.get("required_actions") or [])
            if isinstance(a, dict)
        ],
    }


def _idempotency_key(header_value: str | None) -> str:
    if header_value is None or not header_value.strip():
        return new_idempotency_key()
    key = header_value.strip()
    if len(key.encode("utf-8")) > 255:
        raise HTTPException(status_code=400, detail="Idempotency-Key must be at most 255 bytes")
    return key


def _build_trade_body(req: WhopTradeRequest, account_id: str) -> dict[str, Any]:
    """Build a strict Whop POST /trades body from validated route input."""
    if req.type == "order":
        if not req.instrument_type or not req.market:
            raise HTTPException(status_code=400, detail="instrument_type and market are required for an order")
        if not req.order_type:
            raise HTTPException(status_code=400, detail="order_type is required for an order")
        body: dict[str, Any] = {
            "type": "order",
            "account_id": account_id,
            "instrument_type": req.instrument_type,
            "market": req.market.strip(),
            "order_type": req.order_type,
        }

        is_trigger = req.order_type in {"take_profit", "stop_loss"}
        if req.side is not None:
            body["side"] = req.side
        elif not is_trigger:
            raise HTTPException(status_code=400, detail="side is required for market and limit orders")

        has_size = req.size is not None
        has_notional = req.notional is not None
        if is_trigger:
            if has_size and has_notional:
                raise HTTPException(status_code=400, detail="Send only one of size or notional")
            if has_size:
                body["size"] = _decimal_str(req.size, "size")
            elif has_notional:
                body["notional"] = _decimal_str(req.notional, "notional")
            if not req.trigger_price:
                raise HTTPException(status_code=400, detail="trigger_price is required for take_profit/stop_loss orders")
            body["trigger_price"] = _decimal_str(req.trigger_price, "trigger_price")
            if req.leverage is not None:
                raise HTTPException(status_code=400, detail="leverage is not accepted on take_profit/stop_loss orders")
            return body

        if has_size == has_notional:
            raise HTTPException(status_code=400, detail="Send exactly one of size or notional")
        if has_size:
            body["size"] = _decimal_str(req.size, "size")
        else:
            body["notional"] = _decimal_str(req.notional, "notional")

        if req.order_type == "limit":
            if not req.price:
                raise HTTPException(status_code=400, detail="price is required for limit orders")
            body["price"] = _decimal_str(req.price, "price")
            if req.time_in_force is not None:
                body["time_in_force"] = req.time_in_force
        else:
            if req.slippage_bps is not None:
                if not 1 <= req.slippage_bps <= 1000:
                    raise HTTPException(status_code=400, detail="slippage_bps must be between 1 and 1000")
                body["slippage_bps"] = req.slippage_bps

        if req.instrument_type == "perpetual":
            if req.reduce_only is not None:
                body["reduce_only"] = req.reduce_only
            if req.reduce_only:
                if req.leverage is not None:
                    raise HTTPException(status_code=400, detail="leverage is not accepted on reduce-only orders")
            else:
                if req.leverage is None or req.leverage < 1:
                    raise HTTPException(status_code=400, detail="leverage (1..market max) is required for perpetual orders")
                body["leverage"] = req.leverage
                if req.stop_loss is not None:
                    body["stop_loss"] = req.stop_loss
                if req.take_profit is not None:
                    body["take_profit"] = req.take_profit

        if req.client_order_id is not None:
            body["client_order_id"] = req.client_order_id
        return body

    if req.type == "close":
        if not req.market:
            raise HTTPException(status_code=400, detail="market is required to close a position")
        if req.instrument_type and req.instrument_type != "perpetual":
            raise HTTPException(status_code=400, detail="close only supports perpetual markets")
        return {
            "type": "close",
            "account_id": account_id,
            "instrument_type": "perpetual",
            "market": req.market.strip(),
        }

    # deposit / withdraw move funds between the Whop wallet and trading balance.
    if req.amount is None:
        raise HTTPException(status_code=400, detail="amount is required for deposit/withdraw trades")
    amount = _decimal_str(req.amount, "amount")
    return {"type": req.type, "account_id": account_id, "amount": amount}


@router.get("/config")
async def whop_config() -> dict[str, Any]:
    return {
        "environment": whop_environment(),
        "api_version_date": whop_api_version_date(),
        "api_base_url": whop_base_url(),
        "platform_account_id": whop_platform_account_id(),
        "api_key_configured": bool(whop_client_key()),
    }


def whop_client_key() -> str:
    from atlas.application.whop_client import whop_api_key

    return whop_api_key()


@router.post("/signup")
async def whop_signup(
    payload: WhopSignupRequest,
    request: Request,
    user: AuthenticatedUser | None = CurrentUserDep,
) -> dict[str, Any]:
    owner_key = _owner_key(request, user)
    email = (payload.email or "").strip().lower() or (_request_email(request, user) or "")
    if not EMAIL_RE.match(email):
        raise HTTPException(status_code=400, detail="A valid email address is required")
    title = (payload.title or _request_title(request) or "").strip() or None
    environment = whop_environment()
    external_id = external_id_for_owner(owner_key)
    store = _store()
    client = _client()

    existing = store.get(owner_key, environment)
    if existing is not None:
        try:
            account = await client.get_account(existing["account_id"], include_trading=True)
            return {
                "owner_key": owner_key,
                "external_id": existing["external_id"],
                "account": account,
                "summary": whop_account_summary(account),
                "created": False,
            }
        except WhopAPIError as exc:
            if not _is_missing_account_error(exc):
                raise _whop_error(exc) from exc
            existing = await _recreate_missing_account(client, store, existing)
            try:
                account = await client.get_account(existing["account_id"], include_trading=True)
            except WhopAPIError as retry_exc:
                raise _whop_error(retry_exc) from retry_exc
            return {
                "owner_key": owner_key,
                "external_id": existing["external_id"],
                "account": account,
                "summary": whop_account_summary(account),
                "created": True,
            }
        except WhopConfigurationError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    try:
        created = await client.create_account(
            email=email,
            external_id=external_id,
            title=title,
            metadata={"platform": "atlas", "environment": environment},
        )
    except WhopConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except WhopAPIError as exc:
        raise _whop_error(exc) from exc

    account_id = created.get("id")
    if not account_id:
        raise HTTPException(status_code=502, detail="Whop did not return an account ID")
    mapping = store.upsert(
        owner_key=owner_key,
        email=email,
        external_id=external_id,
        account_id=account_id,
        environment=environment,
        title=title,
    )
    try:
        account = await client.get_account(account_id, include_trading=True)
    except WhopAPIError:
        # Creation succeeded; fall back to the POST /accounts response.
        account = created
    return {
        "owner_key": owner_key,
        "external_id": mapping["external_id"],
        "account": account,
        "summary": whop_account_summary(account),
        "created": True,
    }


@router.get("/account")
async def whop_account(
    request: Request,
    user: AuthenticatedUser | None = CurrentUserDep,
) -> dict[str, Any]:
    owner_key = _owner_key(request, user)
    mapping = _require_mapping(_store(), owner_key)
    try:
        account = await _client().get_account(mapping["account_id"], include_trading=True)
        return {
            "owner_key": owner_key,
            "account_id": mapping["account_id"],
            "account": account,
            "summary": whop_account_summary(account),
        }
    except WhopAPIError as exc:
        raise _whop_error(exc) from exc


@router.get("/account/fees")
async def whop_account_fees(
    request: Request,
    user: AuthenticatedUser | None = CurrentUserDep,
) -> dict[str, Any]:
    owner_key = _owner_key(request, user)
    mapping = _require_mapping(_store(), owner_key)
    try:
        return await _client().get_account_fees(mapping["account_id"])
    except WhopAPIError as exc:
        raise _whop_error(exc) from exc


@router.post("/deposits")
async def whop_create_deposit(
    payload: WhopDepositRequest,
    request: Request,
    user: AuthenticatedUser | None = CurrentUserDep,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> dict[str, Any]:
    owner_key = _owner_key(request, user)
    store = _store()
    mapping = _require_mapping(store, owner_key)
    amount = payload.amount
    if amount is not None and amount <= 0:
        raise HTTPException(status_code=400, detail="amount must be positive")
    client = _client()
    key = _idempotency_key(idempotency_key)
    try:
        return await client.create_deposit(
            destination=mapping["account_id"],
            amount=amount,
            currency=payload.currency,
            idempotency_key=key,
        )
    except WhopConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except WhopAPIError as exc:
        if _is_missing_account_error(exc):
            mapping = await _recreate_missing_account(client, store, mapping)
            try:
                return await client.create_deposit(
                    destination=mapping["account_id"],
                    amount=amount,
                    currency=payload.currency,
                    # Error responses are idempotently replayed by Whop, so a
                    # retry after recreating the account needs a fresh key.
                    idempotency_key=new_idempotency_key(),
                )
            except WhopAPIError as retry_exc:
                raise _whop_error(retry_exc) from retry_exc
        raise _whop_error(exc) from exc


@router.get("/markets")
async def whop_markets(
    instrument_type: Literal["perpetual", "spot"] | None = Query(default=None),
    first: int = Query(default=50, ge=1, le=100),
    after: str | None = Query(default=None),
    last: int | None = Query(default=None, ge=1, le=100),
    before: str | None = Query(default=None),
    q: str | None = Query(default=None, max_length=64),
) -> dict[str, Any]:
    try:
        result = await _client().list_markets(
            instrument_type=instrument_type,
            first=first,
            after=after,
            last=last,
            before=before,
        )
    except WhopAPIError as exc:
        raise _whop_error(exc) from exc

    data = result.get("data", []) if isinstance(result, dict) else []
    if q and q.strip():
        needle = q.strip().lower()
        data = [m for m in data if needle in str(m.get("id", "")).lower()]
        result = {**result, "data": data}
    return result


@router.post("/trades")
async def whop_create_trade(
    payload: WhopTradeRequest,
    request: Request,
    user: AuthenticatedUser | None = CurrentUserDep,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> dict[str, Any]:
    owner_key = _owner_key(request, user)
    store = _store()
    mapping = _require_mapping(store, owner_key)
    body = _build_trade_body(payload, mapping["account_id"])
    key = _idempotency_key(idempotency_key)
    client = _client()
    try:
        trade = await client.create_trade(body, idempotency_key=key)
        return {"trade": trade, "idempotency_key": key}
    except WhopConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except WhopAPIError as exc:
        if _is_missing_account_error(exc):
            mapping = await _recreate_missing_account(client, store, mapping)
            body["account_id"] = mapping["account_id"]
            try:
                trade = await client.create_trade(body, idempotency_key=new_idempotency_key())
                return {"trade": trade, "idempotency_key": key}
            except WhopAPIError as retry_exc:
                raise _whop_error(retry_exc) from retry_exc
        raise _whop_error(exc) from exc


@router.get("/trades")
async def whop_list_trades(
    request: Request,
    user: AuthenticatedUser | None = CurrentUserDep,
    status: str | None = Query(default=None),
    type: str | None = Query(default=None),
    order: str | None = Query(default=None),
    direction: str | None = Query(default=None),
    first: int = Query(default=50, ge=1, le=100),
    after: str | None = Query(default=None),
    last: int | None = Query(default=None, ge=1, le=100),
    before: str | None = Query(default=None),
) -> dict[str, Any]:
    owner_key = _owner_key(request, user)
    mapping = _require_mapping(_store(), owner_key)
    try:
        return await _client().list_trades(
            account_id=mapping["account_id"],
            status=status,
            type=type,
            order=order,
            direction=direction,
            first=first,
            after=after,
            last=last,
            before=before,
        )
    except WhopAPIError as exc:
        raise _whop_error(exc) from exc


@router.get("/trades/{trade_id}")
async def whop_get_trade(
    trade_id: str,
    request: Request,
    user: AuthenticatedUser | None = CurrentUserDep,
) -> dict[str, Any]:
    owner_key = _owner_key(request, user)
    mapping = _require_mapping(_store(), owner_key)
    try:
        trade = await _client().get_trade(trade_id)
    except WhopAPIError as exc:
        raise _whop_error(exc) from exc
    if trade.get("account_id") != mapping["account_id"]:
        raise HTTPException(status_code=404, detail="Trade not found for this account")
    return trade


@router.post("/trades/{trade_id}/cancel")
async def whop_cancel_trade(
    trade_id: str,
    request: Request,
    user: AuthenticatedUser | None = CurrentUserDep,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> dict[str, Any]:
    owner_key = _owner_key(request, user)
    mapping = _require_mapping(_store(), owner_key)
    client = _client()
    try:
        trade = await client.get_trade(trade_id)
        if trade.get("account_id") != mapping["account_id"]:
            raise HTTPException(status_code=404, detail="Trade not found for this account")
        if trade.get("status") in TERMINAL_STATUSES:
            raise HTTPException(status_code=409, detail=f"Trade is already {trade.get('status')}")
        key = _idempotency_key(idempotency_key)
        result = await client.cancel_trade(trade_id, idempotency_key=key)
        return {"trade": result, "idempotency_key": key}
    except WhopAPIError as exc:
        raise _whop_error(exc) from exc
