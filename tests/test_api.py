import asyncio
import os
import unittest
from threading import Event
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import Mock, patch

import anyio
from fastapi import Request
from fastapi.testclient import TestClient

import agent
import api


class APITests(unittest.TestCase):
    def setUp(self):
        self.posts = [{
            "id": "p1", "author": "writer", "date": "2026-01-02", "likes": 12,
            "shares": 3, "text": "A camera in Jaipur", "hashtags": ["Travel", "Jaipur"],
            "comments": [{"id": "c1", "author": "reader", "text": "Nice", "likes": 1}],
        }, {
            "id": "p2", "author": "reader", "date": "2026-02-01", "likes": 20,
            "shares": 6, "text": "Books to read", "hashtags": ["Travel", "Books"],
            "comments": [],
        }]
        self.database = Mock()
        self.store = SimpleNamespace(
            COLLECTION="test_social", _get_client=Mock(return_value=self.database),
            index_posts=Mock(), close_client=Mock(),
        )
        self.llm = Mock()
        self.ask = Mock(return_value="The dataset's average likes are 16.")
        for active_patch in (
            patch.object(agent, "POSTS", []),
            patch.object(agent, "load_posts", return_value=self.posts),
            patch.object(agent, "_vector_store", self.store),
            patch.object(agent, "llm", None),
            patch.object(agent, "Groq", return_value=self.llm),
            patch.object(agent, "ask", self.ask),
            patch.dict(os.environ, {"QDRANT_URL": "", "SOCIALRAG_LOG_LEVEL": "WARNING"}),
        ):
            active_patch.start()
            self.addCleanup(active_patch.stop)
        self.client = TestClient(api.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def test_lifespan_populates_posts_and_initializes_resources(self):
        self.assertEqual(agent.POSTS, self.posts)
        self.store.index_posts.assert_called_once_with(self.posts, force_reindex=False)
        self.store._get_client.assert_called_once()
        agent.Groq.assert_called_once_with(timeout=30.0, max_retries=0)

    def test_health_reports_real_connection_and_configuration(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["post_count"], 2)
        self.assertEqual(result["model"], "openai/gpt-oss-120b")
        self.assertEqual(result["relevance_threshold"], agent.MIN_RELEVANCE_SCORE)
        self.assertEqual(result["max_question_length"], agent.MAX_QUESTION_LENGTH)
        self.assertEqual(result["qdrant"], {
            "status": "connected", "mode": "local", "collection": "test_social",
        })
        self.database.get_collection.assert_called_once_with("test_social")

    def test_qdrant_failure_is_degraded_without_leaking_details(self):
        self.database.get_collection.side_effect = RuntimeError("secret connection details")
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["qdrant"]["status"], "unavailable")
        self.assertNotIn("secret connection details", response.text)

    def test_slow_health_probe_has_a_deadline_and_worker_is_drained(self):
        release = Event()
        self.database.get_collection.side_effect = lambda collection: release.wait(timeout=2)
        started = perf_counter()
        try:
            with patch.object(api, "HEALTH_CHECK_TIMEOUT", 0.02):
                response = self.client.get("/health")
            self.assertEqual(response.status_code, 503)
            self.assertLess(perf_counter() - started, 1)
        finally:
            release.set()

    def test_stats_are_computed_from_loaded_posts(self):
        response = self.client.get("/api/dataset/stats")
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["total_posts"], 2)
        self.assertEqual(result["total_comments"], 1)
        self.assertEqual(result["date_range"], {"start": "2026-01-02", "end": "2026-02-01"})
        self.assertEqual(result["top_hashtags"][0], {"tag": "Travel", "count": 2})
        self.assertEqual(len(result["suggested_questions"]), 6)
        self.assertNotIn("text", result)

    def test_empty_dataset_has_null_date_range(self):
        with patch.object(agent, "POSTS", []):
            result = self.client.get("/api/dataset/stats").json()
        self.assertEqual(result["date_range"], {"start": None, "end": None})
        self.assertEqual(result["top_hashtags"], [])
        self.assertEqual(result["total_comments"], 0)

    def test_chat_calls_original_agent_and_measures_latency(self):
        question = "  What are the average likes?\n"
        response = self.client.post("/api/chat", json={"question": question})
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["answer"], self.ask.return_value)
        self.assertEqual(result["status"], "success")
        self.assertGreaterEqual(result["latency_ms"], 0)
        self.ask.assert_called_once_with(question, max_steps=5)

    def test_explicit_step_limit_is_forwarded(self):
        self.client.post("/api/chat", json={"question": "Camera posts", "max_steps": 10})
        self.ask.assert_called_once_with("Camera posts", max_steps=10)

    def test_guardrail_and_budget_messages_are_byte_for_byte_unchanged(self):
        for message in (
            agent.NO_RELEVANT_RESULTS_MESSAGE, agent.OUTPUT_BUDGET_EXHAUSTED_MESSAGE,
            "Stopped: too many tool steps.",
        ):
            with self.subTest(message=message):
                self.ask.return_value = message
                response = self.client.post("/api/chat", json={"question": "Dataset question"})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["answer"], message)
                self.assertEqual(response.json()["status"], "success")

    def test_question_and_step_validation_do_not_call_agent(self):
        cases = [
            ({"question": " \n"}, "Please enter a question."),
            ({"question": "x" * (agent.MAX_QUESTION_LENGTH + 1)}, "Question is too long."),
            ({"question": 123}, "Question must be a string."),
            ({"question": "x", "max_steps": 0}, "positive integer"),
            ({"question": "x", "max_steps": True}, "positive integer"),
            ({"question": "x", "max_steps": "5"}, "positive integer"),
            ({"question": "x", "max_steps": 11}, "must not exceed"),
            ({"question": "x", "extra": "not allowed"}, "Extra inputs"),
        ]
        for payload, detail in cases:
            with self.subTest(payload=payload):
                response = self.client.post("/api/chat", json=payload)
                self.assertEqual(response.status_code, 422)
                self.assertIn(detail, response.json()["detail"])
        self.ask.assert_not_called()

    def test_unicode_limit_matches_python_code_points(self):
        question = "\U0001f600" * agent.MAX_QUESTION_LENGTH
        response = self.client.post("/api/chat", json={"question": question})
        self.assertEqual(response.status_code, 200)
        self.ask.assert_called_once_with(question, max_steps=5)

    def test_oversized_and_malformed_json_are_rejected(self):
        response = self.client.post("/api/chat", content=b"x" * 40_000,
                                    headers={"Content-Type": "application/json"})
        self.assertEqual(response.status_code, 413)
        response = self.client.post("/api/chat", content="{",
                                    headers={"Content-Type": "application/json"})
        self.assertEqual(response.status_code, 422)
        self.ask.assert_not_called()

    def test_provider_failure_keeps_message_but_uses_error_http_status(self):
        message = "The language model service is rate limited. Please try again shortly."
        self.ask.return_value = message
        response = self.client.post("/api/chat", json={"question": "Camera posts"})
        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.json()["answer"], message)
        self.assertEqual(response.json()["status"], "error")
        self.assertEqual(response.headers["Retry-After"], "30")

    def test_unexpected_failure_is_sanitized_and_releases_capacity(self):
        self.ask.side_effect = RuntimeError("private provider detail")
        response = self.client.post("/api/chat", json={"question": "Camera posts"})
        self.assertEqual(response.status_code, 500)
        self.assertNotIn("private provider detail", response.text)
        self.ask.side_effect = None
        self.assertEqual(self.client.post("/api/chat", json={"question": "Camera posts"}).status_code, 200)

    def test_busy_or_unready_application_rejects_requests(self):
        slots = api.app.state.chat_slots
        for _ in range(4):
            slots.acquire()
        try:
            response = self.client.post("/api/chat", json={"question": "Camera posts"})
            self.assertEqual(response.status_code, 429)
        finally:
            for _ in range(4):
                slots.release()
        api.app.state.ready = False
        self.assertEqual(self.client.post("/api/chat", json={"question": "x"}).status_code, 503)
        self.assertEqual(self.client.get("/api/dataset/stats").status_code, 503)
        self.ask.assert_not_called()

    def test_default_cors_and_security_headers(self):
        with patch.dict(os.environ, {"ALLOWED_ORIGINS": ""}):
            self.assertEqual(api._allowed_origins(), ["http://localhost:5173", "*"])
        with patch.dict(os.environ, {"ALLOWED_ORIGINS": " https://app.vercel.app/,http://localhost:5173 "}):
            self.assertEqual(api._allowed_origins(), ["https://app.vercel.app", "http://localhost:5173"])
        response = self.client.options("/api/chat", headers={
            "Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        })
        self.assertEqual(response.status_code, 200)
        self.assertIn(response.headers["Access-Control-Allow-Origin"], ["*", "http://localhost:5173"])
        self.assertEqual(response.headers["X-Content-Type-Options"], "nosniff")
        self.assertEqual(response.headers["Cache-Control"], "no-store")


class LifespanCleanupTests(unittest.TestCase):
    def test_shutdown_closes_clients(self):
        store = SimpleNamespace(_get_client=Mock(), close_client=Mock())
        llm = Mock()
        with patch.object(agent, "init_agent"), patch.object(agent, "_vector_store", store), \
                patch.object(agent, "llm", llm):
            with TestClient(api.app):
                self.assertTrue(api.app.state.ready)
            store.close_client.assert_called_once()
            llm.close.assert_called_once()
            self.assertIsNone(agent.llm)
            self.assertFalse(api.app.state.ready)

    def test_invalid_dataset_fails_startup_before_opening_vector_store(self):
        with patch.object(agent, "load_posts", return_value=[{"id": "invalid"}]), \
                patch.object(agent, "_vector_store", None), patch.object(agent, "llm", None), \
                patch.object(agent, "_get_vector_store") as get_store:
            with self.assertRaisesRegex(ValueError, "Dataset validation failed"):
                with TestClient(api.app):
                    pass
        get_store.assert_not_called()
        self.assertFalse(api.app.state.ready)

    def test_startup_failure_still_closes_created_client(self):
        store = SimpleNamespace(index_posts=Mock(side_effect=RuntimeError("unavailable")), close_client=Mock())
        with patch.object(agent, "load_posts", return_value=[]), \
                patch.object(agent, "_vector_store", store), patch.object(agent, "llm", None):
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                with TestClient(api.app):
                    pass
        store.close_client.assert_called_once()


class CancellationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.store = SimpleNamespace(_get_client=Mock(), close_client=Mock())
        self.llm = Mock()
        for active_patch in (
            patch.object(agent, "init_agent"),
            patch.object(agent, "_vector_store", self.store),
            patch.object(agent, "llm", self.llm),
        ):
            active_patch.start()
            self.addCleanup(active_patch.stop)

    async def test_cancelled_anyio_scope_still_closes_clients(self):
        with anyio.CancelScope() as scope:
            async with api.lifespan(api.app):
                scope.cancel()
        self.store.close_client.assert_called_once()
        self.llm.close.assert_called_once()
        self.assertFalse(api.app.state.ready)

    async def test_cancelled_chat_waiter_keeps_capacity_until_worker_finishes(self):
        started, release, finished = Event(), Event(), Event()

        def blocked_ask(question, max_steps):
            started.set()
            release.wait(timeout=3)
            finished.set()
            return "Dataset answer"

        lifecycle = api.lifespan(api.app)
        await lifecycle.__aenter__()
        request = Request({"type": "http", "app": api.app, "method": "POST",
                           "path": "/api/chat", "headers": []})
        with patch.object(agent, "ask", side_effect=blocked_ask):
            task = asyncio.create_task(api.chat(api.ChatRequest(question="Dataset question"), request))
            self.assertTrue(await asyncio.to_thread(started.wait, 1))
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual(api.app.state.chat_slots._value, 3)
            shutdown = asyncio.create_task(lifecycle.__aexit__(None, None, None))
            try:
                await asyncio.sleep(0)
                self.assertFalse(finished.is_set())
                self.store.close_client.assert_not_called()
                self.llm.close.assert_not_called()
            finally:
                release.set()
                await asyncio.wait_for(shutdown, 3)
        self.assertTrue(finished.is_set())
        self.assertEqual(api.app.state.chat_slots._value, 4)
        self.store.close_client.assert_called_once()
        self.llm.close.assert_called_once()

    async def test_native_cancellation_during_cleanup_waits_for_clients(self):
        closing, release = Event(), Event()

        def blocked_close():
            closing.set()
            release.wait(timeout=3)

        self.store.close_client.side_effect = blocked_close
        lifecycle = api.lifespan(api.app)
        await lifecycle.__aenter__()
        shutdown = asyncio.create_task(lifecycle.__aexit__(None, None, None))
        try:
            self.assertTrue(await asyncio.to_thread(closing.wait, 1))
            shutdown.cancel()
            await asyncio.sleep(0)
            self.llm.close.assert_not_called()
        finally:
            release.set()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(shutdown, 3)
        self.llm.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
