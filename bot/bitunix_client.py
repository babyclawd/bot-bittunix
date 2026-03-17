"""
Bitunix Futures API Client.

Handles authentication (double SHA-256 signing), market data,
account info, order placement, position management, and leverage config.
Uses synchronous requests library.
"""
import hashlib
import time
import json
import uuid
import logging
from typing import Optional, Dict, Any, List

import requests

from bot.config import (
    BITUNIX_API_KEY, BITUNIX_SECRET_KEY, BITUNIX_BASE_URL,
    MAX_RETRIES, RETRY_DELAY,
)

logger = logging.getLogger(__name__)


class BitunixClient:
    """Synchronous client for Bitunix Futures API."""

    def __init__(
        self,
        api_key: str = BITUNIX_API_KEY,
        secret_key: str = BITUNIX_SECRET_KEY,
        base_url: str = BITUNIX_BASE_URL,
    ):
        self.api_key = api_key
        self.secret_key = secret_key
        self.base_url = base_url
        self._session = requests.Session()

    def close(self):
        self._session.close()

    # ── Authentication ──────────────────────────────────────

    @staticmethod
    def _sha256(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _sign(self, nonce: str, timestamp: str, query_params: str, body: str) -> str:
        """
        Double SHA-256 signing as per Bitunix docs:
          digest = SHA256(nonce + timestamp + api_key + query_params + body)
          sign   = SHA256(digest + secret_key)
        """
        digest_input = nonce + timestamp + self.api_key + query_params + body
        digest = self._sha256(digest_input)
        sign = self._sha256(digest + self.secret_key)
        return sign

    def _build_headers(self, query_params: str = "", body: str = "") -> Dict[str, str]:
        nonce = uuid.uuid4().hex
        timestamp = str(int(time.time() * 1000))
        sign = self._sign(nonce, timestamp, query_params, body)
        return {
            "api-key": self.api_key,
            "nonce": nonce,
            "timestamp": timestamp,
            "sign": sign,
            "Content-Type": "application/json",
            "language": "en-US",
        }

    @staticmethod
    def _sorted_query_string(params: Dict[str, Any]) -> str:
        """Sort params by ASCII key order, remove spaces."""
        if not params:
            return ""
        sorted_items = sorted(params.items(), key=lambda x: x[0])
        return "".join(f"{k}{v}" for k, v in sorted_items).replace(" ", "")

    @staticmethod
    def _sorted_body_string(body: Dict[str, Any]) -> str:
        """JSON body string with sorted keys, no spaces."""
        if not body:
            return ""
        return json.dumps(body, separators=(",", ":"), sort_keys=True)

    # ── HTTP helpers ────────────────────────────────────────

    def _request(
        self,
        method: str,
        path: str,
        params: Optional[Dict] = None,
        body: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """Execute authenticated API request with retries."""
        url = f"{self.base_url}{path}"
        params = params or {}
        body = body or {}

        query_str = self._sorted_query_string(params)
        body_str = self._sorted_body_string(body) if method == "POST" else ""

        last_error = None

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                # Rebuild headers each attempt (fresh nonce/timestamp)
                headers = self._build_headers(query_str, body_str)

                if method == "GET":
                    resp = self._session.get(url, params=params, headers=headers, timeout=15)
                else:
                    # CRITICAL: send body_str (same string used for signing)
                    # Using json=body would re-serialize with different formatting
                    resp = self._session.post(url, data=body_str, headers=headers, timeout=15)

                data = resp.json()

                if data.get("code") == 0:
                    return data.get("data", data)
                else:
                    error_msg = f"API error: code={data.get('code')} msg={data.get('msg')}"
                    logger.warning(f"[Attempt {attempt}] {error_msg}")
                    last_error = error_msg

            except Exception as e:
                logger.warning(f"[Attempt {attempt}] Request failed: {e}")
                last_error = str(e)

            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY * attempt)

        raise Exception(f"API request failed after {MAX_RETRIES} attempts: {last_error}")

    def get(self, path: str, params: Optional[Dict] = None) -> Dict:
        return self._request("GET", path, params=params)

    def post(self, path: str, body: Optional[Dict] = None) -> Dict:
        return self._request("POST", path, body=body)

    # ── Market Data ─────────────────────────────────────────

    # Map numeric intervals to Bitunix suffix format
    _INTERVAL_FMT = {
        "1": "1m", "5": "5m", "15": "15m", "30": "30m",
        "60": "1h", "240": "4h", "1440": "1d",
    }

    def get_klines(
        self,
        symbol: str,
        interval: str,
        start_time: Optional[int] = None,
        end_time: Optional[int] = None,
        limit: int = 200,
    ) -> List[Dict]:
        """
        Get candlestick/kline data.
        interval: accepts numeric ("15","60","240") or suffix ("15m","1h","4h").
        """
        # Convert numeric to suffix format (Bitunix requires "15m" not "15")
        fmt_interval = self._INTERVAL_FMT.get(interval, interval)

        # Bitunix requires startTime for klines
        if not start_time:
            import time as _time
            # Map interval to ms for default lookback
            ms_map = {"1m": 60000, "5m": 300000, "15m": 900000, "30m": 1800000,
                       "1h": 3600000, "4h": 14400000, "1d": 86400000}
            bar_ms = ms_map.get(fmt_interval, 900000)
            start_time = int(_time.time() * 1000) - (bar_ms * limit)

        params = {
            "symbol": symbol,
            "interval": fmt_interval,
            "startTime": str(start_time),
        }
        if end_time:
            params["endTime"] = str(end_time)

        result = self.get("/api/v1/futures/market/kline", params)
        if isinstance(result, list):
            return result
        return result if isinstance(result, list) else result.get("klineList", result.get("list", []))

    def get_ticker(self, symbol: str) -> Dict:
        """Get current market ticker for a symbol."""
        result = self.get("/api/v1/futures/market/tickers", {})
        if isinstance(result, list):
            for item in result:
                if isinstance(item, dict) and item.get("symbol") == symbol:
                    return item
        return {}

    def get_trading_pairs(self, symbol: Optional[str] = None) -> Any:
        """Get trading pair info."""
        params = {}
        if symbol:
            params["symbol"] = symbol
        return self.get("/api/v1/futures/market/trading_pairs", params)

    # ── Account ─────────────────────────────────────────────

    def get_account(self, margin_coin: str = "USDT") -> Dict:
        """Get futures account balance and margin info."""
        params = {"marginCoin": margin_coin}
        return self.get("/api/v1/futures/account", params)

    def get_leverage_margin_mode(self, symbol: str) -> Dict:
        params = {"symbol": symbol}
        return self.get("/api/v1/futures/account/get_leverage_margin_mode", params)

    def change_leverage(self, symbol: str, leverage: int, margin_coin: str = "USDT") -> Dict:
        body = {
            "symbol": symbol,
            "leverage": leverage,
            "marginCoin": margin_coin,
        }
        return self.post("/api/v1/futures/account/change_leverage", body)

    # ── Positions ───────────────────────────────────────────

    def get_pending_positions(self, symbol: Optional[str] = None) -> List:
        params = {}
        if symbol:
            params["symbol"] = symbol
        result = self.get("/api/v1/futures/position/get_pending_positions", params)
        if isinstance(result, list):
            return result
        return result.get("positionList", [])

    def get_history_positions(self, symbol: Optional[str] = None, limit: int = 50) -> List:
        params = {"limit": str(limit)}
        if symbol:
            params["symbol"] = symbol
        result = self.get("/api/v1/futures/position/get_history_positions", params)
        if isinstance(result, list):
            return result
        return result.get("positionList", [])

    # ── Orders ──────────────────────────────────────────────

    def place_order(
        self,
        symbol: str,
        side: str,
        qty: str,
        order_type: str = "MARKET",
        trade_side: str = "OPEN",
        price: Optional[str] = None,
        effect: str = "GTC",
        reduce_only: bool = False,
        client_id: Optional[str] = None,
        tp_price: Optional[str] = None,
        tp_stop_type: str = "LAST_PRICE",
        tp_order_type: str = "MARKET",
        tp_order_price: Optional[str] = None,
        sl_price: Optional[str] = None,
        sl_stop_type: str = "LAST_PRICE",
        sl_order_type: str = "MARKET",
        sl_order_price: Optional[str] = None,
    ) -> Dict:
        """Place a futures order."""
        body = {
            "symbol": symbol,
            "side": side,
            "qty": qty,
            "orderType": order_type,
            "tradeSide": trade_side,
            "reduceOnly": reduce_only,
        }
        if price and order_type == "LIMIT":
            body["price"] = price
            body["effect"] = effect
        if client_id:
            body["clientId"] = client_id
        if tp_price:
            body["tpPrice"] = tp_price
            body["tpStopType"] = tp_stop_type
            body["tpOrderType"] = tp_order_type
            if tp_order_price:
                body["tpOrderPrice"] = tp_order_price
        if sl_price:
            body["slPrice"] = sl_price
            body["slStopType"] = sl_stop_type
            body["slOrderType"] = sl_order_type
            if sl_order_price:
                body["slOrderPrice"] = sl_order_price
        return self.post("/api/v1/futures/trade/place_order", body)

    def place_tpsl_order(
        self,
        symbol: str,
        position_id: str,
        tp_price: Optional[str] = None,
        tp_stop_type: str = "LAST_PRICE",
        sl_price: Optional[str] = None,
        sl_stop_type: str = "LAST_PRICE",
    ) -> Dict:
        """Set TP/SL on ENTIRE position (not partial)."""
        body = {"symbol": symbol, "positionId": position_id}
        if tp_price:
            body["tpPrice"] = tp_price
            body["tpStopType"] = tp_stop_type
        if sl_price:
            body["slPrice"] = sl_price
            body["slStopType"] = sl_stop_type
        return self.post("/api/v1/futures/tpsl/position/place_order", body)

    def cancel_orders(self, symbol: str, order_ids: List[str]) -> Dict:
        order_list = [{"orderId": oid} for oid in order_ids]
        body = {"symbol": symbol, "orderList": order_list}
        return self.post("/api/v1/futures/trade/cancel_orders", body)

    def get_order_detail(self, order_id: str) -> Dict:
        params = {"orderId": order_id}
        return self.get("/api/v1/futures/trade/get_order_detail", params)

    def get_pending_orders(self, symbol: Optional[str] = None) -> List:
        params = {}
        if symbol:
            params["symbol"] = symbol
        result = self.get("/api/v1/futures/trade/get_pending_orders", params)
        if isinstance(result, list):
            return result
        return result.get("orderList", [])

    def close_position(
        self,
        symbol: str,
        side: str,
        qty: str,
        position_id: Optional[str] = None,
    ) -> Dict:
        """Close a position with opposite MARKET order."""
        close_side = "SELL" if side == "BUY" else "BUY"
        body = {
            "symbol": symbol,
            "side": close_side,
            "qty": qty,
            "orderType": "MARKET",
            "tradeSide": "CLOSE",
            "reduceOnly": True,
        }
        if position_id:
            body["positionId"] = position_id
        return self.post("/api/v1/futures/trade/place_order", body)
