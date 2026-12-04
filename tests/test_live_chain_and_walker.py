from __future__ import annotations

import unittest
from datetime import date, datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

from src.mcp_clients.alpaca import AlpacaPaperClient, _extract_alpaca_uuid, is_third_friday_opex
from src.mcp_clients.tradingview import TechnicalStructure, TradingViewClient


class _FakeResp:
    def __init__(self, status_code: int, payload: dict | list) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = str(payload)

    def json(self):
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class TestLiveChainAndWalker(unittest.TestCase):
    def test_extract_alpaca_uuid(self) -> None:
        uid = "12345678-1234-5678-1234-567812345678"
        self.assertEqual(_extract_alpaca_uuid(f"alpaca-{uid}"), uid)
        self.assertEqual(_extract_alpaca_uuid(uid), uid)
        self.assertIsNone(_extract_alpaca_uuid("alpaca-abcdef123456"))

    def test_regime4_bear_call_validation_allows_downtrend_with_atr_cushion(self) -> None:
        tv = TradingViewClient(
            structures={
                "SPY": TechnicalStructure(
                    ticker="SPY",
                    price=580.0,
                    daily_ema50=592.0,
                    daily_ema200=560.0,
                    rsi_4h=42.0,
                    atr_14=8.5,
                    horizontal_support_poc=570.0,
                    horizontal_resistance_ceiling=602.0,
                    last_1h_close=580.0,
                )
            }
        )
        # Normal regime rejects because 4H RSI <= 68
        ok_norm, _ = tv.validate_bear_call_structure("SPY", 595.0, panic_regime=False)
        self.assertFalse(ok_norm)

        # Panic regime allows downtrending stock with >= 1 ATR cushion ($580 + $8.5 = $588.5 <= $595)
        ok_panic, reason = tv.validate_bear_call_structure("SPY", 595.0, panic_regime=True)
        self.assertTrue(ok_panic, reason)

        # Panic regime rejects strike too close to spot (< 1 ATR and below resistance)
        ok_tight, _ = tv.validate_bear_call_structure("SPY", 584.0, panic_regime=True)
        self.assertFalse(ok_tight)

    @patch("src.mcp_clients.alpaca.httpx.Client")
    def test_scan_live_option_chains_selects_fresh_delta_spreads(self, mock_client_cls: MagicMock) -> None:
        mock_http = MagicMock()
        mock_client_cls.return_value.__enter__.return_value = mock_http

        contracts_resp = _FakeResp(
            200,
            {
                "option_contracts": [
                    {"symbol": "SPY261224P00560000", "type": "put", "strike_price": "560", "expiration_date": "2026-12-24", "open_interest": "1200"},
                    {"symbol": "SPY261224P00555000", "type": "put", "strike_price": "555", "expiration_date": "2026-12-24", "open_interest": "900"},
                    {"symbol": "SPY261224C00605000", "type": "call", "strike_price": "605", "expiration_date": "2026-12-24", "open_interest": "1500"},
                    {"symbol": "SPY261224C00610000", "type": "call", "strike_price": "610", "expiration_date": "2026-12-24", "open_interest": "1100"},
                ]
            },
        )
        snaps_resp = _FakeResp(
            200,
            {
                "snapshots": {
                    "SPY261224P00560000": {"latestQuote": {"bp": 4.20, "ap": 4.30}, "greeks": {"delta": -0.24}, "impliedVolatility": 0.28},
                    "SPY261224P00555000": {"latestQuote": {"bp": 2.45, "ap": 2.55}, "greeks": {"delta": -0.17}, "impliedVolatility": 0.29},
                    "SPY261224C00605000": {"latestQuote": {"bp": 3.80, "ap": 3.90}, "greeks": {"delta": 0.25}, "impliedVolatility": 0.26},
                    "SPY261224C00610000": {"latestQuote": {"bp": 2.05, "ap": 2.15}, "greeks": {"delta": 0.16}, "impliedVolatility": 0.25},
                }
            },
        )
        acct_resp = _FakeResp(
            200,
            {"account_number": "PA35XZXE8ZZE", "portfolio_value": "10000", "cash": "10000", "options_buying_power": "10000"},
        )

        def fake_get(url: str, **kwargs):
            if "/v2/account" in url:
                return acct_resp
            if "/v2/options/contracts" in url:
                return contracts_resp
            if "/v1beta1/options/snapshots" in url:
                return snaps_resp
            raise AssertionError(f"Unexpected GET {url}")

        mock_http.get.side_effect = fake_get

        client = AlpacaPaperClient(api_key="PKTEST", secret_key="SKTEST")
        scanned = client.scan_live_option_chains(
            tickers=["SPY"],
            panic_regime=False,
            reference_date=date(2026, 11, 19),
        )
        self.assertIn("SPY_BULL_PUT", scanned)
        self.assertIn("SPY_BEAR_CALL", scanned)
        self.assertEqual(scanned["SPY_BULL_PUT"].short_leg.strike_price, 560.0)
        self.assertEqual(scanned["SPY_BULL_PUT"].long_leg.strike_price, 555.0)
        self.assertAlmostEqual(scanned["SPY_BULL_PUT"].mid_credit, 1.75, places=2)
        self.assertEqual(scanned["SPY_BEAR_CALL"].short_leg.strike_price, 605.0)
        self.assertEqual(scanned["SPY_BEAR_CALL"].long_leg.strike_price, 610.0)
        self.assertAlmostEqual(scanned["SPY_BEAR_CALL"].mid_credit, 1.75, places=2)

    @patch("src.mcp_clients.alpaca.httpx.Client")
    def test_walk_open_live_orders_patches_working_credit_limit(self, mock_client_cls: MagicMock) -> None:
        mock_http = MagicMock()
        mock_client_cls.return_value.__enter__.return_value = mock_http

        old_uid = "11111111-2222-3333-4444-555555555555"
        new_uid = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        created_old = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat().replace("+00:00", "Z")

        acct_resp = _FakeResp(
            200,
            {"account_number": "PA35XZXE8ZZE", "portfolio_value": "10000", "cash": "10000", "options_buying_power": "10000"},
        )
        open_orders_resp = _FakeResp(
            200,
            [
                {
                    "id": old_uid,
                    "order_class": "mleg",
                    "limit_price": "-1.62",
                    "created_at": created_old,
                    "legs": [
                        {"symbol": "AAPL261218C00365000", "side": "sell"},
                        {"symbol": "AAPL261218C00370000", "side": "buy"},
                    ],
                }
            ],
        )
        snaps_resp = _FakeResp(
            200,
            {
                "snapshots": {
                    "AAPL261218C00365000": {"latestQuote": {"bp": 3.50, "ap": 3.60}},
                    "AAPL261218C00370000": {"latestQuote": {"bp": 1.95, "ap": 2.05}},
                }
            },
        )
        patch_resp = _FakeResp(200, {"id": new_uid})

        def fake_get(url: str, **kwargs):
            if "/v2/account" in url:
                return acct_resp
            if "/v2/orders" in url:
                return open_orders_resp
            if "/v1beta1/options/snapshots" in url:
                return snaps_resp
            raise AssertionError(f"Unexpected GET {url}")

        mock_http.get.side_effect = fake_get
        mock_http.patch.return_value = patch_resp

        client = AlpacaPaperClient(api_key="PKTEST", secret_key="SKTEST")
        walked = client.walk_open_live_orders(step_decrement=0.02, min_credit_ratio=0.30)

        self.assertEqual(len(walked), 1)
        self.assertEqual(walked[0]["old_order_id"], old_uid)
        self.assertEqual(walked[0]["new_order_id"], new_uid)
        self.assertEqual(walked[0]["old_credit"], 1.62)
        self.assertEqual(walked[0]["new_credit"], 1.60)
        mock_http.patch.assert_called_once()
        _, kwargs = mock_http.patch.call_args
        self.assertEqual(kwargs["json"], {"limit_price": "-1.60"})

    @patch("src.mcp_clients.alpaca.httpx.Client")
    def test_walk_open_live_orders_crosses_mid_toward_natural_on_paper_api(self, mock_client_cls: MagicMock) -> None:
        mock_http = MagicMock()
        mock_client_cls.return_value.__enter__.return_value = mock_http

        old_uid = "11111111-2222-3333-4444-555555555555"
        new_uid = "bbbbbbbb-cccc-dddd-eeee-ffffffffffff"
        created_old = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat().replace("+00:00", "Z")

        acct_resp = _FakeResp(
            200,
            {"account_number": "PA35XZXE8ZZE", "portfolio_value": "10000", "cash": "10000", "options_buying_power": "10000"},
        )
        # Resting order is ALREADY at live mid (-1.55), while natural credit = 3.50 - 2.05 = 1.45
        open_orders_resp = _FakeResp(
            200,
            [
                {
                    "id": old_uid,
                    "order_class": "mleg",
                    "limit_price": "-1.55",
                    "created_at": created_old,
                    "legs": [
                        {"symbol": "AAPL261218C00365000", "side": "sell"},
                        {"symbol": "AAPL261218C00370000", "side": "buy"},
                    ],
                }
            ],
        )
        snaps_resp = _FakeResp(
            200,
            {
                "snapshots": {
                    "AAPL261218C00365000": {"latestQuote": {"bp": 3.50, "ap": 3.60}},
                    "AAPL261218C00370000": {"latestQuote": {"bp": 1.95, "ap": 2.05}},
                }
            },
        )
        patch_resp = _FakeResp(200, {"id": new_uid})

        def fake_get(url: str, **kwargs):
            if "/v2/account" in url:
                return acct_resp
            if "/v2/orders" in url:
                return open_orders_resp
            if "/v1beta1/options/snapshots" in url:
                return snaps_resp
            raise AssertionError(f"Unexpected GET {url}")

        mock_http.get.side_effect = fake_get
        mock_http.patch.return_value = patch_resp

        client = AlpacaPaperClient(
            api_key="PKTEST",
            secret_key="SKTEST",
            base_url="https://paper-api.alpaca.markets",
        )
        walked = client.walk_open_live_orders(step_decrement=0.02, min_credit_ratio=0.30)

        self.assertEqual(len(walked), 1)
        self.assertEqual(walked[0]["old_credit"], 1.55)
        self.assertEqual(walked[0]["new_credit"], 1.53)
        _, kwargs = mock_http.patch.call_args
        self.assertEqual(kwargs["json"], {"limit_price": "-1.53"})

    def test_uw_seed_from_option_candidates_populates_missing_tickers(self) -> None:
        from src.mcp_clients.robinhood import OptionLegQuote, SpreadCandidateQuote
        from src.mcp_clients.unusual_whales import UnusualWhalesClient

        uw = UnusualWhalesClient()
        self.assertNotIn("SPY", uw._snapshots)
        self.assertNotIn("NVDA", uw._snapshots)

        spy_bc = SpreadCandidateQuote(
            ticker="SPY",
            strategy="BEAR_CALL_SPREAD",
            expiration_date="2026-12-31",
            dte=37,
            short_leg=OptionLegQuote("SPY261231C00750000", "SPY", "2026-12-31", 37, 750.0, "call", 3.50, 3.60, 3.55, 0.24, 0.26, 1200),
            long_leg=OptionLegQuote("SPY261231C00755000", "SPY", "2026-12-31", 37, 755.0, "call", 1.80, 1.90, 1.85, 0.16, 0.25, 900),
        )
        nvda_bc = SpreadCandidateQuote(
            ticker="NVDA",
            strategy="BEAR_CALL_SPREAD",
            expiration_date="2026-12-31",
            dte=37,
            short_leg=OptionLegQuote("NVDA261231C00185000", "NVDA", "2026-12-31", 37, 185.0, "call", 4.10, 4.20, 4.15, 0.25, 0.58, 2500),
            long_leg=OptionLegQuote("NVDA261231C00190000", "NVDA", "2026-12-31", 37, 190.0, "call", 2.35, 2.45, 2.40, 0.17, 0.56, 1800),
        )
        techs = {
            "SPY": TechnicalStructure("SPY", 722.0, 752.0, 737.0, 42.6, 18.4, 686.0, 775.0, 722.0),
            "NVDA": TechnicalStructure("NVDA", 165.0, 194.0, 202.0, 48.5, 15.6, 124.0, 220.0, 165.0),
        }
        seeded = uw.seed_from_option_candidates(
            {"SPY_BEAR_CALL": spy_bc, "NVDA_BEAR_CALL": nvda_bc},
            vix_price=28.60,
            technical_structures=techs,
        )
        self.assertIn("SPY", seeded)
        self.assertIn("NVDA", seeded)
        spy_snap = uw.get_flow_snapshot("SPY")
        self.assertEqual(spy_snap.days_to_earnings, 999)
        self.assertGreaterEqual(spy_snap.iv_rank, 42.0)
        bc_ok, _ = uw.validate_bear_call_flow("SPY", min_iv_rank=42.0)
        self.assertTrue(bc_ok)

    @patch("src.mcp_clients.alpaca.httpx.Client")
    def test_scan_prefers_monthly_opex_and_skips_illiquid_natural_credit(self, mock_client_cls: MagicMock) -> None:
        self.assertTrue(is_third_friday_opex("2026-12-18"))
        self.assertTrue(is_third_friday_opex("2027-01-15"))
        self.assertFalse(is_third_friday_opex("2026-12-31"))

        mock_http = MagicMock()
        mock_client_cls.return_value.__enter__.return_value = mock_http

        acct_resp = _FakeResp(
            200,
            {"account_number": "PA35XZXE8ZZE", "portfolio_value": "10000", "cash": "10000", "options_buying_power": "10000"},
        )
        # Provide both 2026-12-18 (monthly OPEX, 24 DTE) and 2026-12-31 (weekly, 37 DTE closer to 35)
        contracts_resp = _FakeResp(
            200,
            {
                "option_contracts": [
                    {"symbol": "SPY261218C00750000", "type": "call", "strike_price": "750", "expiration_date": "2026-12-18", "open_interest": "15000"},
                    {"symbol": "SPY261218C00755000", "type": "call", "strike_price": "755", "expiration_date": "2026-12-18", "open_interest": "12000"},
                    {"symbol": "SPY261231C00750000", "type": "call", "strike_price": "750", "expiration_date": "2026-12-31", "open_interest": "400"},
                    {"symbol": "SPY261231C00755000", "type": "call", "strike_price": "755", "expiration_date": "2026-12-31", "open_interest": "300"},
                    # Illiquid put pair on Dec 18 (natural credit = 3.00 - 2.60 = 0.40 < 1.25)
                    {"symbol": "SPY261218P00690000", "type": "put", "strike_price": "690", "expiration_date": "2026-12-18", "open_interest": "100"},
                    {"symbol": "SPY261218P00685000", "type": "put", "strike_price": "685", "expiration_date": "2026-12-18", "open_interest": "100"},
                ]
            },
        )
        snaps_resp = _FakeResp(
            200,
            {
                "snapshots": {
                    "SPY261218C00750000": {"latestQuote": {"bp": 3.80, "ap": 3.95}, "greeks": {"delta": 0.24}, "impliedVolatility": 0.25},
                    "SPY261218C00755000": {"latestQuote": {"bp": 2.05, "ap": 2.18}, "greeks": {"delta": 0.16}, "impliedVolatility": 0.24},
                    "SPY261218P00690000": {"latestQuote": {"bp": 3.00, "ap": 4.50}, "greeks": {"delta": -0.24}, "impliedVolatility": 0.28},
                    "SPY261218P00685000": {"latestQuote": {"bp": 1.60, "ap": 2.60}, "greeks": {"delta": -0.17}, "impliedVolatility": 0.29},
                }
            },
        )

        def fake_get(url: str, **kwargs):
            if "/v2/account" in url:
                return acct_resp
            if "/v2/options/contracts" in url:
                return contracts_resp
            if "/v1beta1/options/snapshots" in url:
                return snaps_resp
            raise AssertionError(f"Unexpected GET {url}")

        mock_http.get.side_effect = fake_get
        client = AlpacaPaperClient(api_key="PKTEST", secret_key="SKTEST")
        scanned = client.scan_live_option_chains(
            tickers=["SPY"],
            panic_regime=False,
            reference_date=date(2026, 11, 24),
        )
        # Selected monthly 2026-12-18 over weekly 2026-12-31
        self.assertIn("SPY_BEAR_CALL", scanned)
        self.assertEqual(scanned["SPY_BEAR_CALL"].expiration_date, "2026-12-18")
        # Rejected illiquid put spread ($1.50 leg spread & $0.40 natural credit)
        self.assertNotIn("SPY_BULL_PUT", scanned)

    def test_summarize_live_alpaca_spreads_groups_legs_for_discord(self) -> None:
        from src.workers.scheduled_paper_check import _summarize_live_alpaca_spreads

        positions = [
            {"symbol": "AMZN261231P00230000", "qty": "-2", "unrealized_pl": "800"},
            {"symbol": "AMZN261231P00225000", "qty": "2", "unrealized_pl": "-774"},
            {"symbol": "GLD261231C00340000", "qty": "-2", "unrealized_pl": "-20"},
            {"symbol": "GLD261231C00345000", "qty": "2", "unrealized_pl": "-80"},
        ]
        summary = _summarize_live_alpaca_spreads(positions)
        self.assertEqual(summary["active_spreads_count"], 2)
        self.assertEqual(summary["open_legs_count"], 4)
        self.assertAlmostEqual(summary["total_unrealized_pnl_usd"], -74.0, places=2)
        self.assertTrue(any("Bull Put Credit Spread" in s and "$230/$225" in s and "+$26.00" in s for s in summary["spread_labels"]))
        self.assertTrue(any("Bear Call Credit Spread" in s and "$340/$345" in s and "-$100.00" in s for s in summary["spread_labels"]))
        self.assertTrue(all("50% GTC TP" in s for s in summary["spread_labels"]))

    def test_dispatch_live_order_alerts_notifies_on_new_and_filled(self) -> None:
        import tempfile
        from pathlib import Path
        from src.notifications.notifier import Notifier
        from src.workers.scheduled_paper_check import _dispatch_live_order_alerts

        fake_alpaca = MagicMock()
        fake_alpaca._has_live_credentials.return_value = True
        notifier = Notifier(webhook_url="")

        with tempfile.TemporaryDirectory() as tmp:
            state_file = Path(tmp) / "notified.json"
            # Cold boot seeds without spamming
            fake_alpaca.fetch_live_orders.return_value = [
                {"id": "old-1", "order_class": "mleg", "status": "filled", "qty": "2", "filled_avg_price": "-1.50", "legs": []}
            ]
            self.assertEqual(_dispatch_live_order_alerts(fake_alpaca, notifier, state_path=state_file), [])
            self.assertEqual(len(notifier.sent_messages), 0)

            # New order submitted + another filled -> 2 Discord alerts with spread type & management strategy
            fake_alpaca.fetch_live_orders.return_value = [
                {
                    "id": "ord-new-1",
                    "order_class": "mleg",
                    "status": "new",
                    "replaces": None,
                    "qty": "2",
                    "limit_price": "-1.65",
                    "legs": [
                        {"symbol": "SPY261218P00700000", "position_intent": "sell_to_open"},
                        {"symbol": "SPY261218P00695000", "position_intent": "buy_to_open"},
                    ],
                },
                {
                    "id": "ord-fill-2",
                    "order_class": "mleg",
                    "status": "filled",
                    "qty": "3",
                    "filled_avg_price": "-1.40",
                    "legs": [
                        {"symbol": "AAPL261218C00360000", "position_intent": "sell_to_open"},
                        {"symbol": "AAPL261218C00365000", "position_intent": "buy_to_open"},
                    ],
                },
            ]
            events = _dispatch_live_order_alerts(fake_alpaca, notifier, state_path=state_file)
            self.assertEqual(len(events), 2)
            self.assertEqual(len(notifier.sent_messages), 2)
            titles = [m["title"] for m in notifier.sent_messages]
            self.assertTrue(any("ORDER SUBMITTED" in t and "Bull Put Credit Spread" in t for t in titles))
            self.assertTrue(any("POSITION FILLED" in t and "Bear Call Credit Spread" in t for t in titles))
            self.assertTrue(all("management_strategy" in m["metadata"] for m in notifier.sent_messages))

    @patch("src.ml_engine.gemini_fill_advisor.httpx.Client")
    def test_gemini_fill_advisor_enforces_safety_floor_on_stalled_order(self, mock_http_cls: MagicMock) -> None:
        from src.ml_engine.gemini_fill_advisor import GeminiFillAdvisor

        mock_http = MagicMock()
        mock_http_cls.return_value.__enter__.return_value = mock_http
        # Gemini recommends $1.25 natural credit on 2x $5 spread (valid: 50% profit = $125 >= $100)
        mock_http.post.return_value = _FakeResp(
            200,
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": '{"action": "REPLACE", "recommended_credit": 1.25, "rationale": "Cross natural credit to fill."}'
                                }
                            ]
                        }
                    }
                ]
            },
        )
        advisor = GeminiFillAdvisor(api_key="AIzaTestKey", model="gemini-2.5-flash-lite")
        res = advisor.advise_stalled_order(
            legs_desc="AMZN261231P00230000/AMZN261231P00225000",
            contracts=2,
            spread_width=5.0,
            current_limit_credit=1.50,
            live_mid_credit=1.65,
            live_natural_credit=1.25,
            min_credit_floor=1.50,
            age_minutes=18.5,
        )
        self.assertEqual(res["action"], "REPLACE")
        self.assertEqual(res["recommended_credit"], 1.25)

        # If Gemini recommends an unsafe $0.75 credit (< $1.15 hard floor), Python overrides to HOLD
        mock_http.post.return_value = _FakeResp(
            200,
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": '{"action": "REPLACE", "recommended_credit": 0.75, "rationale": "Force fill."}'
                                }
                            ]
                        }
                    }
                ]
            },
        )
        res_bad = advisor.advise_stalled_order(
            legs_desc="AMZN261231P00230000/AMZN261231P00225000",
            contracts=2,
            spread_width=5.0,
            current_limit_credit=1.50,
            live_mid_credit=1.65,
            live_natural_credit=0.75,
            min_credit_floor=1.50,
            age_minutes=18.5,
        )
        self.assertEqual(res_bad["action"], "HOLD")
        self.assertIsNone(res_bad["recommended_credit"])

    def test_sync_live_alpaca_positions_hydrates_spreads_for_monitor(self) -> None:
        from src.db.session import LightweightSession
        from src.mcp_clients.unusual_whales import UnusualWhalesClient
        from src.notifications.notifier import Notifier
        from src.workers.scheduled_paper_check import _sync_live_alpaca_positions_to_session

        session = LightweightSession()
        fake_alpaca = MagicMock()
        fake_alpaca._has_live_credentials.return_value = False
        fake_alpaca.fetch_option_snapshots.return_value = {
            "NVDA261231C00155000": {"greeks": {"delta": 0.44}},
            "AMZN261231P00230000": {"greeks": {"delta": -0.18}},
        }
        tv = TradingViewClient(
            structures={
                "AMZN": TechnicalStructure("AMZN", 260.0, 250.0, 240.0, 55.0, 10.0, 245.0, 275.0, 260.0),
                "NVDA": TechnicalStructure("NVDA", 154.0, 150.0, 140.0, 62.0, 8.0, 140.0, 153.0, 154.0),
            }
        )
        uw = UnusualWhalesClient()
        notifier = Notifier(webhook_url="")
        live_positions = [
            {"symbol": "NVDA261231C00155000", "qty": "-2", "avg_entry_price": "8.55", "current_price": "11.35", "unrealized_pl": "-560"},
            {"symbol": "NVDA261231C00160000", "qty": "2", "avg_entry_price": "6.85", "current_price": "8.65", "unrealized_pl": "360"},
            {"symbol": "AMZN261231P00230000", "qty": "-2", "avg_entry_price": "8.05", "current_price": "2.40", "unrealized_pl": "1130"},
            {"symbol": "AMZN261231P00225000", "qty": "2", "avg_entry_price": "6.80", "current_price": "1.67", "unrealized_pl": "-1026"},
        ]
        open_orders = [
            {
                "id": "gtc-amzn-1",
                "legs": [
                    {"symbol": "AMZN261231P00230000", "position_intent": "buy_to_close"},
                    {"symbol": "AMZN261231P00225000", "position_intent": "sell_to_close"},
                ],
            }
        ]
        hydrated = _sync_live_alpaca_positions_to_session(
            session=session,
            alpaca_client=fake_alpaca,
            tv_client=tv,
            uw_client=uw,
            live_positions=live_positions,
            open_orders=open_orders,
            notifier=notifier,
        )
        self.assertEqual(len(hydrated), 2)
        by_ticker = {t.ticker: t for t in hydrated}
        self.assertEqual(by_ticker["NVDA"].strategy, "BEAR_CALL_SPREAD")
        self.assertAlmostEqual(by_ticker["NVDA"].entry_credit, 1.70, places=2)
        self.assertAlmostEqual(by_ticker["NVDA"].current_mark, 2.70, places=2)
        self.assertAlmostEqual(by_ticker["NVDA"].short_delta, 0.44, places=2)
        self.assertEqual(by_ticker["AMZN"].gtc_order_id, "gtc-amzn-1")

    @patch("src.mcp_clients.unusual_whales.httpx.Client")
    def test_uw_refresh_live_flow_overwrites_stale_darkpool_and_ivr(self, mock_client_cls: MagicMock) -> None:
        from src.mcp_clients.unusual_whales import UnusualWhalesClient

        mock_http = MagicMock()
        mock_client_cls.return_value.__enter__.return_value = mock_http

        def fake_get(url: str, **kwargs):
            if "/options-volume" in url:
                return _FakeResp(
                    200,
                    {
                        "data": [
                            {
                                "call_premium": "180000000",
                                "put_premium": "110000000",
                                "net_call_premium": "25000000",
                                "net_put_premium": "-12000000",
                                "call_volume_ask_side": "70000",
                                "call_volume_bid_side": "20000",
                                "put_volume_ask_side": "15000",
                                "put_volume_bid_side": "15000",
                            }
                        ]
                    },
                )
            if "/iv-rank" in url:
                return _FakeResp(200, {"data": [{"iv_rank_1y": "0.18"}, {"iv_rank_1y": "0.54"}]})
            if "/darkpool/" in url:
                return _FakeResp(
                    200,
                    {
                        "data": [
                            {"premium": "900000", "price": "350.10", "nbbo_bid": "350.00", "nbbo_ask": "350.12", "canceled": False},
                            {"premium": "100000", "price": "350.01", "nbbo_bid": "350.00", "nbbo_ask": "350.12", "canceled": False},
                        ]
                    },
                )
            if "/info" in url:
                from datetime import date, timedelta

                if "/ORCL/" in url:
                    ed = (date.today() + timedelta(days=10)).isoformat()
                else:
                    ed = (date.today() + timedelta(days=65)).isoformat()
                return _FakeResp(200, {"data": {"issue_type": "Common Stock", "next_earnings_date": ed}})
            raise AssertionError(f"Unexpected UW GET {url}")

        mock_http.get.side_effect = fake_get
        uw = UnusualWhalesClient(api_key="uw-live-test-key")
        # Before refresh, static AAPL has negative darkpool flow (-742k)
        self.assertLess(uw.get_flow_snapshot("AAPL").darkpool_net_flow_1h, 0)

        res = uw.refresh_live_flow(tickers=["AAPL", "SPY", "ORCL"])
        self.assertTrue(res["AAPL"])
        self.assertTrue(res["SPY"])
        self.assertTrue(res["ORCL"])

        aapl = uw.get_flow_snapshot("AAPL")
        self.assertAlmostEqual(aapl.iv_rank, 54.0, places=1)
        self.assertAlmostEqual(aapl.darkpool_net_flow_1h, 800_000.0, places=1)
        self.assertGreater(aapl.darkpool_flow_zscore, 1.0)
        self.assertGreater(aapl.ask_sweep_ratio, 0.65)
        bp_ok, _ = uw.validate_bull_put_flow("AAPL", min_iv_rank=42.0)
        self.assertTrue(bp_ok)
        # ORCL has live earnings in 10 days -> must be blocked by 40-day Earnings Hazard Filter
        orcl_ok, orcl_reason = uw.validate_bull_put_flow("ORCL", min_iv_rank=42.0)
        self.assertFalse(orcl_ok)
        self.assertIn("Earnings hazard", orcl_reason)

    @patch("src.mcp_clients.alpaca.httpx.Client")
    def test_defensive_exit_uses_unique_client_order_id_and_market_mleg(self, mock_client_cls: MagicMock) -> None:
        mock_http = MagicMock()
        mock_client_cls.return_value.__enter__.return_value = mock_http
        mock_http.post.side_effect = [
            _FakeResp(200, {"id": "11111111-1111-1111-1111-111111111111"}),
            _FakeResp(422, {"message": "rejected"}),
        ]

        client = AlpacaPaperClient(
            api_key="PKTEST",
            secret_key="SKTEST",
            base_url="https://paper-api.alpaca.markets",
        )
        long_key = "LIVE_GLD_BEAR_CALL_SPREAD_2026-12-31_340-345_HARD_STOP_EXIT"
        o1 = client.submit_limit_order(
            idempotency_key=long_key,
            ticker="GLD",
            strategy="BEAR_CALL_SPREAD",
            order_type="DEFENSIVE_EXIT",
            limit_price=2.95,
            contracts=2,
            metadata={"expiration_date": "2026-12-31", "short_strike": 340.0, "long_strike": 345.0},
        )
        o2 = client.submit_limit_order(
            idempotency_key=long_key,
            ticker="GLD",
            strategy="BEAR_CALL_SPREAD",
            order_type="DEFENSIVE_EXIT",
            limit_price=2.95,
            contracts=2,
            metadata={"expiration_date": "2026-12-31", "short_strike": 340.0, "long_strike": 345.0},
        )
        self.assertEqual(o1.mleg_payload["type"], "market")
        self.assertNotIn("limit_price", o1.mleg_payload)
        self.assertLessEqual(len(o1.mleg_payload["client_order_id"]), 48)
        self.assertNotEqual(o1.mleg_payload["client_order_id"], o2.mleg_payload["client_order_id"])
        self.assertTrue(o1.metadata["live_submission_ok"])
        self.assertFalse(o2.metadata["live_submission_ok"])


if __name__ == "__main__":
    unittest.main()
