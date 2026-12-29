"""Forward-only USD-M simulator. No exchange account or order API."""

from datetime import datetime, timezone

UTC = timezone.utc
DAY = 86400
HOUR = 3600
BANK = 1000.0
VERSION = "R12-forward-1"
BOOKS = {
    "C_base": ("C", "订单流基准", 1.0),
    "E_base": ("E", "订单流留任", 1.0),
    "C_guard": ("C+", "C 受限加仓", 1.0),
    "E_long150": ("E+", "E 多头 1.5 倍", 1.5),
    "F_base": ("F", "小币多空", 1.0),
    "CF_guard": ("CF", "80% C + 20% F 受限择时", 1.0),
}


def daystr(ts):
    return datetime.fromtimestamp(ts, UTC).date().isoformat()
