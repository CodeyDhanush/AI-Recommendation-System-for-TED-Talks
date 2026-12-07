"""Unit tests for auth and recommender modules."""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlparse

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import auth
from recommender import TEDTalkRecommender, _is_clean_keyword, parse_tags


class TestAuthModule(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self._orig_db = auth.DB_PATH
        self._orig_init = auth._INITIALIZED_DB_PATH
        auth.DB_PATH = Path(self._tmpdir.name) / "test_users.db"
        auth._INITIALIZED_DB_PATH = None
        auth.init_db()

    def tearDown(self) -> None:
        auth.DB_PATH = self._orig_db
        auth._INITIALIZED_DB_PATH = self._orig_init
        self._tmpdir.cleanup()

    def test_registration_and_email_login(self) -> None:
        ok_guest, _, _ = auth.authenticate_user("guest", "")
        self.assertFalse(ok_guest)

        ok_reg, _, user = auth.register_user("alice_ted", "Alice@Example.com", "secret123")
        self.assertTrue(ok_reg)
        self.assertEqual(user["email"], "alice@example.com")

        ok_dup, msg_dup, _ = auth.register_user("alice_ted", "other@example.com", "secret123")
        self.assertFalse(ok_dup)
        self.assertIn("Username", msg_dup)

        ok_email_login, _, logged = auth.authenticate_user("ALICE@EXAMPLE.COM", "secret123")
        self.assertTrue(ok_email_login)
        self.assertEqual(logged["id"], user["id"])

    def test_google_oauth2_flow(self) -> None:
        url = auth.build_google_auth_url("cid-123", "http://localhost:8501")
        parsed = urlparse(url)
        qs = parse_qs(parsed.query)
        self.assertEqual(qs["client_id"], ["cid-123"])
        self.assertEqual(qs["code_challenge_method"], ["S256"])
        state = qs["state"][0]

        token_resp = MagicMock(ok=True)
        token_resp.json.return_value = {"access_token": "tok-abc"}
        info_resp = MagicMock(ok=True)
        info_resp.json.return_value = {
            "sub": "google-sub-999",
            "email": "GUser@Example.com",
            "email_verified": True,
            "name": "Google User",
        }

        with patch("auth.requests.post", return_value=token_resp), patch(
            "auth.requests.get", return_value=info_resp
        ):
            ok, _, user_obj = auth.exchange_google_code(
                code="auth-code-1",
                state=state,
                client_id="cid-123",
                client_secret="sec-456",
                redirect_uri="http://localhost:8501",
            )
        self.assertTrue(ok)
        self.assertIsNotNone(user_obj)
        self.assertEqual(user_obj["email"], "guser@example.com")
        self.assertEqual(user_obj["auth_provider"], "google")

        # State is one-time use; reusing it must fail
        ok_replay, _, _ = auth.exchange_google_code(
            code="auth-code-1",
            state=state,
            client_id="cid-123",
            client_secret="sec-456",
            redirect_uri="http://localhost:8501",
        )
        self.assertFalse(ok_replay)

        # Password login on OAuth-only account returns helpful message
        ok_pw, msg_pw, _ = auth.authenticate_user("guser@example.com", "anypass")
        self.assertFalse(ok_pw)
        self.assertIn("Google", msg_pw)

    def test_saved_talks_history_and_sessions(self) -> None:
        _, _, user = auth.register_user("bob_ted", "bob@example.com", "secret123")
        uid = user["id"]

        auth.add_user_saved_talk(uid, 10)
        time.sleep(0.01)
        auth.add_user_saved_talk(uid, 25)
        self.assertEqual(auth.get_user_saved_talks(uid), [25, 10])

        auth.record_user_view(uid, 5)
        auth.remove_user_saved_talk(uid, 10)
        self.assertEqual(auth.get_user_saved_talks(uid), [25])

        stats = auth.get_user_stats(uid)
        self.assertEqual(stats["saved_count"], 1)
        self.assertEqual(stats["view_count"], 1)

        tok = auth.create_session_token(uid)
        resolved = auth.get_user_by_session(tok)
        self.assertIsNotNone(resolved)
        self.assertEqual(resolved["username"], "bob_ted")

        # Expire the session and verify it is rejected & pruned
        expired_ts = auth._utc_str(auth._utc_now() - timedelta(days=auth.SESSION_TTL_DAYS + 1))
        conn = auth.get_db_connection()
        try:
            with conn:
                conn.execute("UPDATE user_sessions SET created_at = ? WHERE token = ?", (expired_ts, tok))
        finally:
            conn.close()
        self.assertIsNone(auth.get_user_by_session(tok))

        tok2 = auth.create_session_token(uid)
        auth.delete_session_token(tok2)
        self.assertIsNone(auth.get_user_by_session(tok2))

    def test_captcha_challenge_and_verification(self) -> None:
        uri, code = auth.generate_captcha_challenge(length=5)
        self.assertTrue(uri.startswith("data:image/png;base64,") or uri.startswith("data:image/svg+xml;base64,"))
        self.assertEqual(len(code), 5)
        self.assertTrue(auth.verify_captcha_answer(code, code))
        self.assertTrue(auth.verify_captcha_answer(f" {code.lower()} ", code))
        self.assertFalse(auth.verify_captcha_answer("WRONG", code))
        self.assertFalse(auth.verify_captcha_answer("", code))


class TestRecommenderModule(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self._csv_path = Path(self._tmpdir.name) / "talks.csv"
        df = pd.DataFrame(
            [
                {
                    "talk__id": 1,
                    "talk__name": "The Future of AI Systems",
                    "speaker__name": "Jane Doe",
                    "talk__description": "Artificial intelligence and machine learning in practice.",
                    "talks__tags": "['AI', 'Technology', 'Science']",
                    "event": "TED2024",
                    "transcript": "Artificial intelligence models learn patterns from data.",
                    "related_talks": "[{'id': 2}]",
                },
                {
                    "talk__id": 2,
                    "talk__name": "Machine Learning Ethics",
                    "speaker__name": "John Smith",
                    "talk__description": "Responsible artificial intelligence design and fairness.",
                    "talks__tags": "['AI', 'Ethics']",
                    "event": "TEDx",
                    "transcript": "Artificial intelligence ethics and machine learning safety.",
                    "related_talks": "[]",
                },
                {
                    "talk__id": 3,
                    "talk__name": "What She Said About Waiting",
                    "speaker__name": "Jane Doe",
                    "talk__description": "Storytelling and patience in modern life.",
                    "talks__tags": "['Culture', 'Storytelling']",
                    "event": "TED2023",
                    "transcript": "She said we should wait and listen carefully.",
                    "related_talks": "[]",
                },
                {
                    "talk__id": 4,
                    "talk__name": "Ocean Coral Restoration",
                    "speaker__name": "Marine Biologist",
                    "talk__description": "Rebuilding coral reefs across tropical oceans.",
                    "talks__tags": "['Science', 'Oceans']",
                    "event": "TEDGlobal",
                    "transcript": "Coral reefs support marine biodiversity in warm oceans.",
                    "related_talks": "[]",
                },
            ]
        )
        df.to_csv(self._csv_path, index=False)
        self.engine = TEDTalkRecommender(
            data_path=self._csv_path,
            vectorizer_path=Path(self._tmpdir.name) / "missing_vec.joblib",
            matrix_path=Path(self._tmpdir.name) / "missing_mat.npz",
            allow_fallback_fit=True,
        )

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_helpers(self) -> None:
        self.assertEqual(parse_tags("['AI', 'Design', 'Tech']", limit=2), ["AI", "Design"])
        self.assertEqual(parse_tags("science, art|culture"), ["science", "art", "culture"])
        self.assertEqual(parse_tags(None), [])
        self.assertTrue(_is_clean_keyword("ai"))
        self.assertFalse(_is_clean_keyword("d say"))

    def test_recommendations_and_search(self) -> None:
        recs = self.engine.recommend_by_index(
            0, top_n=3, hybrid=True, exclude_same_speaker=True, include_keywords=True
        )
        self.assertFalse(recs.empty)
        self.assertNotIn(0, recs["catalog_index"].tolist())
        # Talk index 2 shares speaker "Jane Doe" and must be excluded
        self.assertNotIn(2, recs["catalog_index"].tolist())
        self.assertEqual(recs.iloc[0]["catalog_index"], 1)
        self.assertTrue(recs.iloc[0]["is_curated_related"])

        wl_recs = self.engine.recommend_for_watchlist([0], top_n=2, hybrid=True)
        self.assertTrue(wl_recs)
        self.assertNotIn(0, [r["index"] for r in wl_recs])

        hits = self.engine.search_talks("ai ethics")
        hit_indices = [idx for idx, _ in hits]
        self.assertIn(1, hit_indices)
        # Ensure talk 2 ("What She Said About Waiting") does not outrank AI talks via substring "ai" in "said"/"waiting"
        if 2 in hit_indices:
            self.assertLess(hit_indices.index(1), hit_indices.index(2))

    def test_compressed_app_dataset_loading(self) -> None:
        gz_path = Path(self._tmpdir.name) / "talks_app.csv.gz"
        pd.read_csv(self._csv_path).to_csv(gz_path, index=False, compression="gzip")
        gz_engine = TEDTalkRecommender(
            data_path=gz_path,
            vectorizer_path=Path(self._tmpdir.name) / "missing_vec.joblib",
            matrix_path=Path(self._tmpdir.name) / "missing_mat.npz",
            usecols=["talk__id", "talk__name", "talks__tags", "transcript", "related_talks"],
            allow_fallback_fit=True,
        )
        self.assertEqual(len(gz_engine.df), 4)
        recs = gz_engine.recommend_by_index(0, top_n=2)
        self.assertFalse(recs.empty)


class TestEvaluationMetrics(unittest.TestCase):
    def test_ranking_metrics_perfect_and_empty(self) -> None:
        from importlib import import_module

        eval_mod = import_module("05_evaluation")
        p, r, hr, ndcg, ap = eval_mod.ranking_metrics([1, 2, 3, 4, 5], {1, 2}, k=5)
        self.assertAlmostEqual(p, 0.4)
        self.assertAlmostEqual(r, 1.0)
        self.assertAlmostEqual(hr, 1.0)
        self.assertAlmostEqual(ndcg, 1.0)
        self.assertAlmostEqual(ap, 1.0)

        p0, r0, hr0, ndcg0, ap0 = eval_mod.ranking_metrics([3, 4, 5], {1, 2}, k=3)
        self.assertEqual((p0, r0, hr0, ndcg0, ap0), (0.0, 0.0, 0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
