"""Boundary tests for the Flask HTTP server (server.py).

The compression backend modules are stubbed only inside an isolated import
scope (see _import_target), which restores sys.modules immediately. The stubs
therefore never leak into unittest collection, so the real backend tests never
see them regardless of discovery order.
"""

import importlib
import os
import sys
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_BACKENDS = ("caveman_compress_mlm", "caveman_compress_nlp")


class _Behavior:
    mlm_error = None
    mlm_result = "mlm-compressed"
    nlp_result = "nlp-compressed"
    nlp_calls = []
    nlp_modes = []
    detected = "en"


def _fake_mlm_compress(text, language=None, preset="lite", mode="sentence"):
    if _Behavior.mlm_error is not None:
        raise _Behavior.mlm_error
    return _Behavior.mlm_result


def _fake_nlp_compress(text, lang="en", mode="sentence"):
    _Behavior.nlp_calls.append(lang)
    _Behavior.nlp_modes.append(mode)
    return _Behavior.nlp_result


_mlm = types.ModuleType("caveman_compress_mlm")
_mlm.SUPPORTED_LANGUAGES = {
    "en": {},
    "fr": {},
    "sv": {"model": "KB/bert-base-swedish-cased", "spacy": "sv_core_news_sm"},
}
_mlm.detect_language = lambda text: _Behavior.detected
_mlm.compress_text = _fake_mlm_compress
_mlm.get_mlm_model = lambda lang: None
_mlm.InputTooLongError = type("InputTooLongError", (ValueError,), {})

_nlp = types.ModuleType("caveman_compress_nlp")
_nlp.compress_text = _fake_nlp_compress


def _import_target(name):
    """Import `name` fresh under the backend stubs, then restore sys.modules.

    The stubs and the target module live only for the duration of this call;
    afterwards sys.modules is returned to its prior state so nothing leaks into
    collection or contaminates the real backend tests.
    """
    # server imports mcp_server for its protocol core, so mcp_server must be
    # imported under the same stubs and restored with them; otherwise the
    # stub-bound copy would outlive this call.
    prior = {key: sys.modules.pop(key, None) for key in (*_BACKENDS, "mcp_server", name)}
    try:
        sys.modules["caveman_compress_mlm"] = _mlm
        sys.modules["caveman_compress_nlp"] = _nlp
        return importlib.import_module(name)
    finally:
        for key, value in prior.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value


class ServerBoundaryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = _import_target("server")

    def setUp(self):
        _Behavior.mlm_error = None
        _Behavior.nlp_calls = []
        _Behavior.nlp_modes = []
        _Behavior.detected = "en"
        self.client = self.server.app.test_client()

    def test_no_stub_leaks_into_sys_modules(self):
        # The target was imported under stubs in an isolated scope and
        # sys.modules was restored immediately, so no backend stub may remain.
        for name in _BACKENDS:
            mod = sys.modules.get(name)
            self.assertFalse(
                mod is not None and getattr(mod, "__file__", None) is None,
                f"{name} leaked a stub into sys.modules",
            )
        self.assertNotIn("server", sys.modules)

    def test_health(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["status"], "ok")

    def test_missing_json_body(self):
        r = self.client.post("/compress", data="", content_type="application/json")
        self.assertEqual(r.status_code, 400)
        self.assertIn("error", r.get_json())

    def test_malformed_json(self):
        r = self.client.post("/compress", data=b"{not json", content_type="application/json")
        self.assertEqual(r.status_code, 400)
        self.assertIn("error", r.get_json())

    def test_non_object_json_list(self):
        r = self.client.post("/compress", json=[1, 2, 3])
        self.assertEqual(r.status_code, 400)

    def test_non_object_json_string(self):
        r = self.client.post("/compress", json="hello")
        self.assertEqual(r.status_code, 400)

    def test_missing_text(self):
        r = self.client.post("/compress", json={})
        self.assertEqual(r.status_code, 400)

    def test_text_wrong_type(self):
        r = self.client.post("/compress", json={"text": 123})
        self.assertEqual(r.status_code, 400)

    def test_text_empty(self):
        r = self.client.post("/compress", json={"text": "   "})
        self.assertEqual(r.status_code, 400)

    def test_text_too_long(self):
        r = self.client.post("/compress", json={"text": "a" * 4097})
        self.assertEqual(r.status_code, 413)

    def test_request_body_too_large_transport(self):
        # Oversized body is rejected at the transport boundary by Flask's
        # MAX_CONTENT_LENGTH before JSON parsing, returning stable JSON 413.
        r = self.client.post(
            "/compress",
            data=b"x" * (self.server.MAX_CONTENT_LENGTH + 1),
            content_type="application/json",
        )
        self.assertEqual(r.status_code, 413)
        self.assertIn("error", r.get_json())

    def test_invalid_preset(self):
        r = self.client.post("/compress", json={"text": "hello", "preset": "extreme"})
        self.assertEqual(r.status_code, 400)

    def test_preset_wrong_type(self):
        r = self.client.post("/compress", json={"text": "hello", "preset": 5})
        self.assertEqual(r.status_code, 400)

    def test_invalid_mode(self):
        r = self.client.post("/compress", json={"text": "hello", "mode": "paragraph"})
        self.assertEqual(r.status_code, 400)

    def test_invalid_method(self):
        r = self.client.post("/compress", json={"text": "hello", "method": "gpt"})
        self.assertEqual(r.status_code, 400)

    def test_language_wrong_type(self):
        r = self.client.post("/compress", json={"text": "hello", "language": ["en"]})
        self.assertEqual(r.status_code, 400)

    def test_success_default(self):
        r = self.client.post("/compress", json={"text": "hello world"})
        self.assertEqual(r.status_code, 200)
        body = r.get_json()
        self.assertEqual(body["model"], "caveman-mlm-en")
        self.assertFalse(body["fallback"])
        self.assertFalse(body["uncompressed"])

    def test_success_nlp_method(self):
        r = self.client.post("/compress", json={"text": "hello world", "method": "nlp"})
        self.assertEqual(r.status_code, 200)
        body = r.get_json()
        self.assertEqual(body["model"], "caveman-nlp-en")
        self.assertFalse(body["fallback"])

    def test_nlp_method_accepts_text_mode(self):
        r = self.client.post("/compress", json={"text": "hello world", "method": "nlp", "mode": "text"})
        self.assertEqual(r.status_code, 200)
        body = r.get_json()
        self.assertEqual(body["model"], "caveman-nlp-en")
        self.assertEqual(body["preset"], "lite")
        self.assertEqual(body["mode"], "text")
        self.assertEqual(_Behavior.nlp_modes, ["text"])

    def test_nlp_method_rejects_non_lite_preset(self):
        r = self.client.post("/compress", json={"text": "hello world", "method": "nlp", "preset": "full"})
        self.assertEqual(r.status_code, 400)

    def test_mlm_fallback_on_oserror(self):
        _Behavior.mlm_error = OSError("model unavailable")
        r = self.client.post("/compress", json={"text": "hello world"})
        self.assertEqual(r.status_code, 200)
        body = r.get_json()
        self.assertEqual(body["model"], "caveman-nlp-en")
        self.assertTrue(body["fallback"])

    def test_mlm_fallback_reports_effective_preset_mode(self):
        # When MLM falls back to NLP, the response must report the effective
        # preset='lite' (NLP has no preset) and honour the requested mode.
        _Behavior.mlm_error = OSError("model unavailable")
        r = self.client.post("/compress", json={"text": "hello world", "preset": "ultra", "mode": "text"})
        self.assertEqual(r.status_code, 200)
        body = r.get_json()
        self.assertEqual(body["model"], "caveman-nlp-en")
        self.assertTrue(body["fallback"])
        self.assertEqual(body["preset"], "lite")
        self.assertEqual(body["mode"], "text")

    def test_custom_active_language_forced_nlp_uses_manifest_language(self):
        _Behavior.detected = "sv"
        r = self.client.post("/compress", json={"text": "hej världen", "method": "nlp"})
        self.assertEqual(r.status_code, 200)
        body = r.get_json()
        self.assertEqual(body["model"], "caveman-nlp-sv")
        self.assertEqual(_Behavior.nlp_calls, ["sv"])

    def test_custom_active_language_mlm_fallback_uses_manifest_language(self):
        _Behavior.detected = "sv"
        _Behavior.mlm_error = OSError("model unavailable")
        r = self.client.post("/compress", json={"text": "hej världen"})
        self.assertEqual(r.status_code, 200)
        body = r.get_json()
        self.assertEqual(body["model"], "caveman-nlp-sv")
        self.assertTrue(body["fallback"])
        self.assertEqual(_Behavior.nlp_calls, ["sv"])

    def test_nlp_loader_uses_manifest_spacy_model_without_multilingual_fallback(self):
        import caveman_compress_nlp as nlp

        nlp._nlp_models.pop("sv", None)
        with mock.patch.object(
            nlp, "NLP_LANGUAGE_CONFIG", {"sv": {"spacy": "sv_core_news_sm"}}
        ), mock.patch.object(
            nlp.spacy, "load", side_effect=OSError("model unavailable")
        ) as load:
            with self.assertRaises(nlp.ModelUnavailableError):
                nlp.get_nlp_model("sv")

        load.assert_called_once_with("sv_core_news_sm")

    def test_non_active_language_returns_unchanged(self):
        # Spanish is not an active MLM language (default only en/fr), so the
        # input is returned unchanged rather than NLP-compressed or errored.
        _Behavior.detected = "es"
        r = self.client.post("/compress", json={"text": "hola mundo"})
        self.assertEqual(r.status_code, 200)
        body = r.get_json()
        self.assertEqual(body["compressed"], "hola mundo")
        self.assertEqual(body["model"], "caveman-uncompressed-es")
        self.assertFalse(body["fallback"])
        self.assertTrue(body["uncompressed"])
        self.assertEqual(body["compression_ratio"], 1.0)
        self.assertEqual(body["compressed_size"], body["original_size"])

    def test_non_active_explicit_language_returns_unchanged(self):
        r = self.client.post("/compress", json={"text": "hola mundo", "language": "es"})
        self.assertEqual(r.status_code, 200)
        body = r.get_json()
        self.assertEqual(body["compressed"], "hola mundo")
        self.assertEqual(body["model"], "caveman-uncompressed-es")
        self.assertTrue(body["uncompressed"])
        self.assertEqual(body["compression_ratio"], 1.0)

    def test_non_active_language_nlp_method_returns_unchanged(self):
        # Even an explicit method="nlp" must not NLP-compress a non-active
        # language; the input is returned unchanged instead.
        _Behavior.detected = "es"
        r = self.client.post("/compress", json={"text": "hola mundo", "method": "nlp"})
        self.assertEqual(r.status_code, 200)
        body = r.get_json()
        self.assertEqual(body["compressed"], "hola mundo")
        self.assertEqual(body["model"], "caveman-uncompressed-es")
        self.assertTrue(body["uncompressed"])
        self.assertEqual(body["compression_ratio"], 1.0)

    def test_mlm_unexpected_error_is_500(self):
        _Behavior.mlm_error = RuntimeError("boom")
        r = self.client.post("/compress", json={"text": "hello world"})
        self.assertEqual(r.status_code, 500)
        self.assertEqual(r.get_json()["error"], "Internal server error")

    def test_detect_language_none_returns_unknown_unchanged(self):
        # A detector that returns None must be normalized to "unknown" and the
        # input returned unchanged with a stable model tag (not "None").
        _Behavior.detected = None
        r = self.client.post("/compress", json={"text": "some text"})
        self.assertEqual(r.status_code, 200)
        body = r.get_json()
        self.assertEqual(body["compressed"], "some text")
        self.assertEqual(body["language"], "unknown")
        self.assertEqual(body["model"], "caveman-uncompressed-unknown")
        self.assertFalse(body["fallback"])
        self.assertTrue(body["uncompressed"])
        self.assertEqual(body["compression_ratio"], 1.0)

    def test_detect_language_unknown_string_returns_unknown_unchanged(self):
        # A detector that returns the literal "unknown" is unchanged in the
        # response and the input is returned unchanged.
        _Behavior.detected = "unknown"
        r = self.client.post("/compress", json={"text": "some text"})
        self.assertEqual(r.status_code, 200)
        body = r.get_json()
        self.assertEqual(body["compressed"], "some text")
        self.assertEqual(body["language"], "unknown")
        self.assertEqual(body["model"], "caveman-uncompressed-unknown")
        self.assertTrue(body["uncompressed"])
        self.assertEqual(body["compression_ratio"], 1.0)

    def test_mlm_input_too_long_returns_413(self):
        # InputTooLongError raised by an active sentence-mode MLM core call is
        # surfaced as HTTP 413 (not a generic 500).
        _Behavior.mlm_error = self.server.InputTooLongError("sequence too long")
        r = self.client.post("/compress", json={"text": "hello world"})
        self.assertEqual(r.status_code, 413)
        self.assertIn("error", r.get_json())


class McpHttpTransportTest(unittest.TestCase):
    """POST /mcp: the stateless HTTP framing of the shared JSON-RPC core."""

    @classmethod
    def setUpClass(cls):
        cls.server = _import_target("server")

    def setUp(self):
        _Behavior.mlm_error = None
        _Behavior.nlp_calls = []
        _Behavior.nlp_modes = []
        _Behavior.detected = "en"
        self.client = self.server.app.test_client()

    def _post(self, payload, request_id=1):
        return self.client.post(
            "/mcp", json={"jsonrpc": "2.0", "id": request_id, **payload}
        )

    def _call(self, arguments, request_id=3):
        return self.client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": request_id,
                "method": "tools/call",
                "params": {"name": "caveman_compress", "arguments": arguments},
            },
        )

    def test_initialize_round_trip(self):
        r = self._post({"method": "initialize", "params": {}}, request_id=7)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers["Content-Type"], "application/json")
        body = r.get_json()
        self.assertEqual(body["jsonrpc"], "2.0")
        self.assertEqual(body["id"], 7)
        self.assertEqual(body["result"]["protocolVersion"], "2024-11-05")
        self.assertIn("tools", body["result"]["capabilities"])
        self.assertEqual(body["result"]["serverInfo"]["name"], "caveman-compression")

    def test_initialize_echoes_requested_protocol_version(self):
        r = self._post(
            {"method": "initialize", "params": {"protocolVersion": "2025-06-18"}}
        )
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["result"]["protocolVersion"], "2025-06-18")

    def test_initialize_ignores_non_string_protocol_version(self):
        r = self._post({"method": "initialize", "params": {"protocolVersion": 5}})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["result"]["protocolVersion"], "2024-11-05")

    def test_tools_list(self):
        r = self._post({"method": "tools/list"})
        self.assertEqual(r.status_code, 200)
        body = r.get_json()
        self.assertEqual(body["id"], 1)
        names = [tool["name"] for tool in body["result"]["tools"]]
        self.assertIn("caveman_compress", names)

    def test_tools_call_uses_stubbed_backend(self):
        r = self._call({"text": "hello world"})
        self.assertEqual(r.status_code, 200)
        body = r.get_json()
        self.assertNotIn("error", body)
        self.assertEqual(body["result"]["content"][0]["text"], _Behavior.mlm_result)
        self.assertEqual(body["result"]["metadata"]["model"], "caveman-mlm-en")

    def test_notification_is_accepted_without_a_body(self):
        r = self.client.post(
            "/mcp", json={"jsonrpc": "2.0", "method": "notifications/initialized"}
        )
        self.assertEqual(r.status_code, 202)
        self.assertEqual(r.data, b"")

    def test_malformed_body_is_400_parse_error(self):
        r = self.client.post("/mcp", data=b"{not json", content_type="application/json")
        self.assertEqual(r.status_code, 400)
        body = r.get_json()
        self.assertEqual(body["error"]["code"], -32700)
        self.assertIsNone(body["id"])

    def test_non_object_body_is_32600(self):
        r = self.client.post("/mcp", json=[1, 2, 3])
        self.assertEqual(r.status_code, 200)
        body = r.get_json()
        self.assertEqual(body["error"]["code"], -32600)
        self.assertIsNone(body["id"])

    def test_wrong_jsonrpc_version_is_32600(self):
        r = self.client.post("/mcp", json={"jsonrpc": "1.0", "id": 4, "method": "tools/list"})
        self.assertEqual(r.status_code, 200)
        body = r.get_json()
        self.assertEqual(body["error"]["code"], -32600)
        self.assertEqual(body["id"], 4)

    def test_get_is_405_with_allow_post(self):
        r = self.client.get("/mcp")
        self.assertEqual(r.status_code, 405)
        self.assertEqual(r.headers["Allow"], "POST")

    def test_delete_is_405_with_allow_post(self):
        r = self.client.delete("/mcp")
        self.assertEqual(r.status_code, 405)
        self.assertEqual(r.headers["Allow"], "POST")

    def test_tools_call_over_max_input_length_is_invalid_params(self):
        r = self._call({"text": "a" * (self.server.MAX_INPUT_LENGTH + 1)})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["error"]["code"], -32602)

    def test_no_stub_leaks_into_sys_modules(self):
        for name in (*_BACKENDS, "mcp_server"):
            mod = sys.modules.get(name)
            self.assertFalse(
                mod is not None and getattr(mod, "__file__", None) is None,
                f"{name} leaked a stub into sys.modules",
            )
        self.assertNotIn("server", sys.modules)


if __name__ == "__main__":
    unittest.main()
