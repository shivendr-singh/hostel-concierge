"""Read-only access to the hostel's mock data."""

import json
from copy import deepcopy
from datetime import datetime, time
from pathlib import Path
from threading import RLock
from typing import Any


DATA_DIR = Path(__file__).resolve().parents[2] / "data"
_STATE_LOCK = RLock()
_STATE: dict[str, Any] | None = None


class GuestNotFoundError(LookupError):
    """Raised when the app-provided guest identity is not in the mock data."""


def _state() -> dict[str, Any]:
    global _STATE
    if _STATE is None:
        with (DATA_DIR / "guests.json").open(encoding="utf-8") as guests_file:
            guests = json.load(guests_file)
        with (DATA_DIR / "kitchen.json").open(encoding="utf-8") as kitchen_file:
            kitchen = json.load(kitchen_file)
        _STATE = {"guests": guests, "kitchen": kitchen}
    return _STATE


def reset_mock_data() -> None:
    global _STATE
    with _STATE_LOCK:
        _STATE = None


def load_guests() -> list[dict[str, Any]]:
    with _STATE_LOCK:
        return deepcopy(_state()["guests"])


def get_guest(guest_id: str) -> dict[str, Any]:
    with _STATE_LOCK:
        for guest in _state()["guests"]:
            if guest["guest_id"] == guest_id:
                return deepcopy(guest)
    raise GuestNotFoundError(f"No booking was found for guest {guest_id!r}.")


def update_guest_status(
    guest_id: str,
    expected_status: str,
    new_status: str,
) -> dict[str, Any] | None:
    with _STATE_LOCK:
        for guest in _state()["guests"]:
            if guest["guest_id"] == guest_id:
                if guest["status"] != expected_status:
                    return None
                guest["status"] = new_status
                return deepcopy(guest)
    raise GuestNotFoundError(f"No booking was found for guest {guest_id!r}.")


def deduct_stock(order_items: list[dict[str, Any]]) -> None:
    with _STATE_LOCK:
        menu = _state()["kitchen"]["menu"]
        menu_by_id = {item["id"]: item for item in menu}
        for order_item in order_items:
            menu_item = menu_by_id.get(order_item["item_id"])
            if menu_item is None or order_item["quantity"] > menu_item["stock"]:
                available = menu_item["stock"] if menu_item is not None else 0
                name = menu_item["name"] if menu_item is not None else order_item["name"]
                raise ValueError(f"{name} has only {available} available.")
        for order_item in order_items:
            menu_by_id[order_item["item_id"]]["stock"] -= order_item["quantity"]


def get_kitchen_info(now: datetime | None = None) -> dict[str, Any]:
    with _STATE_LOCK:
        kitchen = deepcopy(_state()["kitchen"])

    current_time = (now or datetime.now()).time().replace(tzinfo=None)
    is_open = any(
        time.fromisoformat(hours["opens"])
        <= current_time
        < time.fromisoformat(hours["closes"])
        for hours in kitchen["kitchen_hours"].values()
    )
    return {
        "is_open": is_open,
        "kitchen_hours": kitchen["kitchen_hours"],
        "menu": kitchen["menu"],
    }