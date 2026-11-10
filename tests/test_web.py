import base64
import http.client
import json
import os
from dataclasses import replace
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from bitgenesis.config import load_config
from bitgenesis.tokenizer import BPETokenizer
from bitgenesis.web import LocalHTTPServer, WebApplication


class WebInterfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._storage_patchers = []
        if os.name != "nt":
            cls._storage_patchers = [
                patch(
                    "bitgenesis.family_tree._protect_data",
                    side_effect=lambda data: b"test-protected:"
                    + base64.b64encode(data),
                ),
                patch(
                    "bitgenesis.family_tree._unprotect_data",
                    side_effect=lambda data: base64.b64decode(
                        data.removeprefix(b"test-protected:"),
                        validate=True,
                    ),
                ),
            ]
            for patcher in cls._storage_patchers:
                patcher.start()

    @classmethod
    def tearDownClass(cls) -> None:
        for patcher in cls._storage_patchers:
            patcher.stop()

    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        root = Path(self.temporary_directory.name)
        self.model_path = root / "models" / "bitgenesis.pt"
        self.tokenizer_path = root / "models" / "tokenizer.json"
        self.genesis_path = root / "Genesis.md"
        self.preferences_path = root / "Preferenze.md"
        self.family_tree_path = root / "AlberoGenealogico.json"
        config = replace(
            load_config(),
            datasets_dir=root / "datasets",
            models_dir=root / "models",
        )
        config.datasets_dir.mkdir(parents=True)
        self.app = WebApplication(
            config,
            self.model_path,
            self.tokenizer_path,
            max_new_tokens=80,
            temperature=1.0,
            effort="auto",
            genesis_path=self.genesis_path,
            preferences_path=self.preferences_path,
            family_tree_path=self.family_tree_path,
        )
        self.server = LocalHTTPServer(("127.0.0.1", 0), self.app)
        self.addCleanup(self.server.server_close)
        self.server_thread = threading.Thread(
            target=self.server.serve_forever,
            daemon=True,
        )
        self.server_thread.start()
        self.addCleanup(self.server_thread.join, 2)
        self.addCleanup(self.server.shutdown)

    def request(
        self,
        method: str,
        path: str,
        body: dict[str, object] | None = None,
        *,
        origin: str | None = None,
    ) -> tuple[int, dict[str, object] | str]:
        connection = http.client.HTTPConnection(
            "127.0.0.1",
            self.server.server_port,
            timeout=5,
        )
        self.addCleanup(connection.close)
        headers = {}
        payload = None
        if body is not None:
            payload = json.dumps(body)
            headers["Content-Type"] = "application/json"
        if origin is not None:
            headers["Origin"] = origin
        connection.request(method, path, body=payload, headers=headers)
        response = connection.getresponse()
        content = response.read().decode("utf-8")
        if response.getheader("Content-Type", "").startswith("application/json"):
            return response.status, json.loads(content)
        return response.status, content

    def test_serves_browser_page_and_reports_model_status(self) -> None:
        page_status, page = self.request("GET", "/")
        status_code, status = self.request("GET", "/api/status")

        self.assertEqual(page_status, 200)
        self.assertIsInstance(page, str)
        self.assertIn("BitGenesis", page)
        self.assertIn('<link rel="stylesheet" href="/style.css">', page)
        stylesheet_status, stylesheet = self.request("GET", "/style.css")
        self.assertEqual(stylesheet_status, 200)
        self.assertIsInstance(stylesheet, str)
        self.assertIn(":root", stylesheet)
        self.assertEqual(status_code, 200)
        self.assertEqual(
            status,
            {
                "model_ready": False,
                "training_status": "idle",
                "training_log": "",
            },
        )

    def test_rejects_cross_origin_requests(self) -> None:
        status, response = self.request(
            "POST",
            "/api/reset",
            {},
            origin=f"http://example.test:{self.server.server_port}",
        )

        self.assertEqual(status, 403)
        self.assertIn("error", response)

    def test_chat_reports_missing_model_without_loading_it(self) -> None:
        with patch("bitgenesis.generate.ConversationChat") as chat_class:
            status, response = self.request(
                "POST",
                "/api/chat",
                {"message": "Ciao", "effort": "auto", "agent": "chat"},
                origin=f"http://127.0.0.1:{self.server.server_port}",
            )

        self.assertEqual(status, 409)
        self.assertIn("Modello non disponibile", response["error"])
        chat_class.assert_not_called()

    def test_self_introduction_works_without_a_trained_model(self) -> None:
        with patch("bitgenesis.generate.ConversationChat") as chat_class:
            status, response = self.request(
                "POST",
                "/api/chat",
                {"message": "Presentati.", "effort": "auto", "agent": "chat"},
                origin=f"http://127.0.0.1:{self.server.server_port}",
            )

        self.assertEqual(status, 200)
        self.assertFalse(response["generated"])
        self.assertIn("Sono BitGenesis", response["response"])
        self.assertEqual(response["effort"], "non applicato")
        self.assertEqual(len(self.app.history), 1)
        chat_class.assert_not_called()

    def test_license_question_works_without_a_trained_model(self) -> None:
        with patch("bitgenesis.generate.ConversationChat") as chat_class:
            status, response = self.request(
                "POST",
                "/api/chat",
                {
                    "message": "What license is BitGenesis distributed under?",
                    "effort": "auto",
                    "agent": "chat",
                },
                origin=f"http://127.0.0.1:{self.server.server_port}",
            )

        self.assertEqual(status, 200)
        self.assertFalse(response["generated"])
        self.assertIn("MIT License", response["response"])
        self.assertEqual(response["effort"], "non applicato")
        self.assertEqual(len(self.app.history), 1)
        chat_class.assert_not_called()

    def test_bitpredator_profile_works_without_a_trained_model(self) -> None:
        with patch("bitgenesis.generate.ConversationChat") as chat_class:
            status, response = self.request(
                "POST",
                "/api/chat",
                {
                    "message": "Cosa sai dirmi su Bitpredator?",
                    "effort": "auto",
                    "agent": "chat",
                },
                origin=f"http://127.0.0.1:{self.server.server_port}",
            )

        self.assertEqual(status, 200)
        self.assertFalse(response["generated"])
        self.assertIn("Bitpredator ne è il creatore.", response["response"])
        self.assertIn("https://www.twitch.tv/bitpredator", response["response"])
        self.assertIn("https://github.com/bitpredator", response["response"])
        self.assertEqual(response["effort"], "non applicato")
        self.assertEqual(len(self.app.history), 1)
        chat_class.assert_not_called()

    def test_answers_strong_local_matches_without_a_trained_model(self) -> None:
        self.app.config.datasets_dir.mkdir(parents=True, exist_ok=True)
        (self.app.config.datasets_dir / "profile.txt").write_text(
            "Bitpredator lavora con Python e sviluppa software.",
            encoding="utf-8",
        )

        with patch("bitgenesis.generate.ConversationChat") as chat_class:
            status, response = self.request(
                "POST",
                "/api/chat",
                {
                    "message": "Con quali strumenti lavora Bitpredator?",
                    "effort": "medio",
                    "agent": "chat",
                },
                origin=f"http://127.0.0.1:{self.server.server_port}",
            )

        self.assertEqual(status, 200)
        self.assertFalse(response["generated"])
        self.assertIn("[profile.txt:p1]", response["response"])
        self.assertIn("Python", response["response"])
        self.assertEqual(response["effort"], "non applicato")
        chat_class.assert_not_called()

    def test_retrieves_local_sources_for_model_chat(self) -> None:
        self.model_path.parent.mkdir(parents=True)
        self.model_path.touch()
        self.tokenizer_path.touch()
        self.app.config.datasets_dir.mkdir(parents=True, exist_ok=True)
        source = self.app.config.datasets_dir / "profile.txt"
        source.write_text(
            "Bitpredator è il creatore di BitGenesis e ama Python.",
            encoding="utf-8",
        )

        with patch("bitgenesis.generate.ConversationChat") as chat_class:
            chat = chat_class.return_value
            chat.tokenizer = BPETokenizer.train(
                [source.read_text(encoding="utf-8")],
                vocab_size=256,
            )
            chat.model.config.context_length = 2048
            chat.reply.return_value = "Risposta basata sul corpus."
            status, response = self.request(
                "POST",
                "/api/chat",
                {
                    "message": "Raccontami qualcosa su Bitpredator?",
                    "effort": "medio",
                    "agent": "chat",
                },
                origin=f"http://127.0.0.1:{self.server.server_port}",
            )

        self.assertEqual(status, 200)
        self.assertTrue(response["generated"])
        self.assertIn("Risposta basata sul corpus.", response["response"])
        prompt = chat.reply.call_args.args[0]
        self.assertIn("[profile.txt:p1]", prompt)
        self.assertIn("Bitpredator è il creatore di BitGenesis", prompt)

    def test_standalone_greeting_gets_a_deterministic_reply(self) -> None:
        self.model_path.parent.mkdir(parents=True)
        self.model_path.touch()
        self.tokenizer_path.touch()
        with patch("bitgenesis.generate.ConversationChat") as chat_class:
            status, response = self.request(
                "POST",
                "/api/chat",
                {"message": "Ciao", "effort": "alto", "agent": "chat"},
                origin=f"http://127.0.0.1:{self.server.server_port}",
            )

        self.assertEqual(status, 200)
        self.assertFalse(response["generated"])
        self.assertEqual(
            response["response"],
            "Ciao! Sono BitGenesis. Come posso aiutarti?",
        )
        self.assertEqual(response["effort"], "non applicato")
        chat_class.assert_not_called()

    def test_english_greeting_gets_a_deterministic_reply(self) -> None:
        self.model_path.parent.mkdir(parents=True)
        self.model_path.touch()
        self.tokenizer_path.touch()
        with patch("bitgenesis.generate.ConversationChat") as chat_class:
            status, response = self.request(
                "POST",
                "/api/chat",
                {"message": "Hello", "effort": "auto", "agent": "chat"},
                origin=f"http://127.0.0.1:{self.server.server_port}",
            )

        self.assertEqual(status, 200)
        self.assertEqual(
            response["response"],
            "Hello! I'm BitGenesis. How can I help?",
        )
        chat_class.assert_not_called()

    def test_english_message_sets_response_language_for_the_model(self) -> None:
        self.model_path.parent.mkdir(parents=True)
        self.model_path.touch()
        self.tokenizer_path.touch()
        with patch("bitgenesis.generate.ConversationChat") as chat_class:
            chat_class.return_value.reply.return_value = "A reply."
            status, _response = self.request(
                "POST",
                "/api/chat",
                {"message": "What can I do?", "effort": "auto", "agent": "chat"},
                origin=f"http://127.0.0.1:{self.server.server_port}",
            )

        self.assertEqual(status, 200)
        prompt = chat_class.return_value.reply.call_args.args[0]
        self.assertIn("What can I do?", prompt)
        self.assertIn("reply in English", prompt)
        self.assertIn(
            ("Rule: address the user as User.", "I will call you User."),
            chat_class.return_value.reply.call_args.args[1],
        )

    def test_chat_uses_local_model_and_selected_profile(self) -> None:
        self.model_path.parent.mkdir(parents=True)
        self.model_path.touch()
        self.tokenizer_path.touch()
        with patch("bitgenesis.generate.ConversationChat") as chat_class:
            chat_class.return_value.reply.return_value = "Ciao, Utente!"
            status, response = self.request(
                "POST",
                "/api/chat",
                {
                    "message": "Scrivi una funzione Python",
                    "effort": "alto",
                    "agent": "coding",
                },
                origin=f"http://127.0.0.1:{self.server.server_port}",
            )

        self.assertEqual(status, 200)
        self.assertEqual(
            response,
            {"response": "Ciao, Utente!", "effort": "alto", "generated": True},
        )
        chat_class.assert_called_once_with(self.model_path, self.tokenizer_path)
        call = chat_class.return_value.reply.call_args
        self.assertIn("Istruzioni per l'agente coding", call.args[0])
        self.assertIn("chiedi chiarimenti", call.args[0])
        self.assertIn("test non eseguiti", call.args[0])
        self.assertIn("rispondi in italiano", call.args[0])
        self.assertEqual(call.kwargs["max_new_tokens"], 160)

    def test_saves_and_reads_project_instructions(self) -> None:
        status, response = self.request(
            "POST",
            "/api/instructions",
            {"action": "replace", "text": "Usa risposte concise."},
            origin=f"http://127.0.0.1:{self.server.server_port}",
        )

        self.assertEqual(status, 200)
        self.assertEqual(
            response["instructions"],
            "Usa risposte concise.",
        )
        self.assertEqual(
            self.genesis_path.read_text(encoding="utf-8"),
            "# Istruzioni permanenti per BitGenesis\n\nUsa risposte concise.\n",
        )

    def test_saves_and_reads_explicit_work_preferences(self) -> None:
        status, response = self.request(
            "POST",
            "/api/chat",
            {
                "message": "Preferisco risposte brevi e passaggi numerati.",
                "effort": "auto",
                "agent": "chat",
            },
            origin=f"http://127.0.0.1:{self.server.server_port}",
        )

        self.assertEqual(status, 200)
        self.assertFalse(response["generated"])
        self.assertIn("Ho salvato", response["response"])
        self.assertEqual(
            self.preferences_path.read_text(encoding="utf-8"),
            "# Preferenze di lavoro dell'utente\n\n"
            "- Preferisco risposte brevi e passaggi numerati.\n",
        )
        read_status, stored = self.request("GET", "/api/preferences")
        self.assertEqual(read_status, 200)
        self.assertEqual(
            stored["preferences"],
            "- Preferisco risposte brevi e passaggi numerati.",
        )

    def test_manual_preferences_are_saved_and_used_in_model_prompt(self) -> None:
        self.model_path.parent.mkdir(parents=True)
        self.model_path.touch()
        self.tokenizer_path.touch()
        status, response = self.request(
            "POST",
            "/api/preferences",
            {"action": "append", "text": "Preferisco risposte concise."},
            origin=f"http://127.0.0.1:{self.server.server_port}",
        )
        self.assertEqual(status, 200)
        self.assertEqual(response["preferences"], "- Preferisco risposte concise.")

        with patch("bitgenesis.generate.ConversationChat") as chat_class:
            chat_class.return_value.reply.return_value = "Risposta."
            chat_status, _reply = self.request(
                "POST",
                "/api/chat",
                {
                    "message": "Come posso organizzare il mio lavoro?",
                    "effort": "auto",
                    "agent": "chat",
                },
                origin=f"http://127.0.0.1:{self.server.server_port}",
            )

        self.assertEqual(chat_status, 200)
        prompt = chat_class.return_value.reply.call_args.args[0]
        self.assertIn("Preferenze di lavoro dell'utente", prompt)
        self.assertIn("- Preferisco risposte concise.", prompt)

    def test_chat_adds_explicit_family_relations_and_updates_svg(self) -> None:
        status, response = self.request(
            "POST",
            "/api/chat",
            {
                "message": "TestPersonB è figlio di TestPersonA.",
                "effort": "auto",
                "agent": "chat",
            },
            origin=f"http://127.0.0.1:{self.server.server_port}",
        )

        self.assertEqual(status, 200)
        self.assertFalse(response["generated"])
        self.assertIn("Ho aggiunto 1 relazione genealogica", response["response"])
        tree_status, tree = self.request("GET", "/api/family-tree")
        self.assertEqual(tree_status, 200)
        self.assertEqual(
            tree["parent_child"],
            [{"parent": "TestPersonA", "child": "TestPersonB"}],
        )
        self.assertTrue(self.family_tree_path.is_file())
        self.assertNotIn(b"TestPerson", self.family_tree_path.read_bytes())
        self.assertFalse(self.family_tree_path.with_suffix(".svg").exists())
        svg_status, svg = self.request("GET", "/api/family-tree.svg")
        self.assertEqual(svg_status, 200)
        self.assertIn(
            "Albero genealogico ordinato per generazioni",
            svg if isinstance(svg, str) else "",
        )

    def test_chat_adds_sibling_relationships_and_updates_svg(self) -> None:
        status, response = self.request(
            "POST",
            "/api/chat",
            {
                "message": "TestPersonA e TestPersonB sono fratelli.",
                "effort": "auto",
                "agent": "chat",
            },
            origin=f"http://127.0.0.1:{self.server.server_port}",
        )

        self.assertEqual(status, 200)
        self.assertFalse(response["generated"])
        self.assertIn("Ho aggiunto 1 relazione genealogica", response["response"])
        tree_status, tree = self.request("GET", "/api/family-tree")
        self.assertEqual(tree_status, 200)
        self.assertEqual(
            tree["sibling_pairs"],
            [{"first": "TestPersonA", "second": "TestPersonB"}],
        )
        svg_status, svg = self.request("GET", "/api/family-tree.svg")
        self.assertEqual(svg_status, 200)
        self.assertIn('stroke="#91a9ff"', svg)

    def test_chat_adds_spouse_relationships_and_updates_svg(self) -> None:
        status, response = self.request(
            "POST",
            "/api/chat",
            {
                "message": "TestPersonH e TestPersonK sono marito e moglie",
                "effort": "auto",
                "agent": "chat",
            },
            origin=f"http://127.0.0.1:{self.server.server_port}",
        )

        self.assertEqual(status, 200)
        self.assertFalse(response["generated"])
        self.assertIn("Ho aggiunto 1 relazione genealogica", response["response"])
        tree_status, tree = self.request("GET", "/api/family-tree")
        self.assertEqual(tree_status, 200)
        self.assertEqual(
            tree["spouse_pairs"],
            [{"first": "TestPersonH", "second": "TestPersonK"}],
        )
        svg_status, svg = self.request("GET", "/api/family-tree.svg")
        self.assertEqual(svg_status, 200)
        self.assertIn(">coniugi</text>", svg)

    def test_chat_adds_all_children_from_parent_with_multiple_children(self) -> None:
        status, response = self.request(
            "POST",
            "/api/chat",
            {
                "message": "TestPersonH è il padre di TestPersonI e di TestPersonJ",
                "effort": "auto",
                "agent": "chat",
            },
            origin=f"http://127.0.0.1:{self.server.server_port}",
        )

        self.assertEqual(status, 200)
        self.assertFalse(response["generated"])
        self.assertIn("Ho aggiunto 2 relazioni genealogiche", response["response"])
        tree_status, tree = self.request("GET", "/api/family-tree")
        self.assertEqual(tree_status, 200)
        self.assertEqual(
            tree["parent_child"],
            [
                {"parent": "TestPersonH", "child": "TestPersonI"},
                {"parent": "TestPersonH", "child": "TestPersonJ"},
            ],
        )

    def test_saves_family_fact_without_swallowing_follow_up_question(self) -> None:
        self.model_path.parent.mkdir(parents=True)
        self.model_path.touch()
        self.tokenizer_path.touch()
        with patch("bitgenesis.generate.ConversationChat") as chat_class:
            chat_class.return_value.reply.return_value = "Ha 42 anni."
            status, response = self.request(
                "POST",
                "/api/chat",
                {
                    "message": "TestPersonB è figlio di TestPersonA. Quanti anni ha?",
                    "effort": "auto",
                    "agent": "chat",
                },
                origin=f"http://127.0.0.1:{self.server.server_port}",
            )

        self.assertEqual(status, 200)
        self.assertTrue(response["generated"])
        self.assertEqual(response["response"], "Ha 42 anni.")
        self.assertEqual(
            self.app.family_tree()["parent_child"],
            [{"parent": "TestPersonA", "child": "TestPersonB"}],
        )

    def test_adds_and_removes_family_relations_through_api(self) -> None:
        origin = f"http://127.0.0.1:{self.server.server_port}"
        status, tree = self.request(
            "POST",
            "/api/family-tree",
            {"action": "add", "parent": "TestPersonA", "child": "TestPersonB"},
            origin=origin,
        )
        self.assertEqual(status, 200)
        self.assertEqual(tree["people"], ["TestPersonA", "TestPersonB"])

        status, tree = self.request(
            "POST",
            "/api/family-tree",
            {"action": "remove", "parent": "TestPersonA", "child": "TestPersonB"},
            origin=origin,
        )
        self.assertEqual(status, 200)
        self.assertEqual(tree["people"], [])
        self.assertEqual(tree["parent_child"], [])

    def test_adds_and_removes_sibling_relations_through_api(self) -> None:
        origin = f"http://127.0.0.1:{self.server.server_port}"
        status, tree = self.request(
            "POST",
            "/api/family-tree",
            {
                "action": "add",
                "parent": "TestPersonA",
                "child": "TestPersonB",
                "relation_type": "sibling",
            },
            origin=origin,
        )
        self.assertEqual(status, 200)
        self.assertEqual(tree["people"], ["TestPersonA", "TestPersonB"])
        self.assertEqual(
            tree["sibling_pairs"],
            [{"first": "TestPersonA", "second": "TestPersonB"}],
        )

        status, tree = self.request(
            "POST",
            "/api/family-tree",
            {
                "action": "remove",
                "parent": "TestPersonA",
                "child": "TestPersonB",
                "relation_type": "sibling",
            },
            origin=origin,
        )
        self.assertEqual(status, 200)
        self.assertEqual(tree["people"], [])
        self.assertEqual(tree["sibling_pairs"], [])

    def test_adds_and_removes_spouse_relations_through_api(self) -> None:
        origin = f"http://127.0.0.1:{self.server.server_port}"
        status, tree = self.request(
            "POST",
            "/api/family-tree",
            {
                "action": "add",
                "parent": "TestPersonH",
                "child": "TestPersonK",
                "relation_type": "spouse",
            },
            origin=origin,
        )
        self.assertEqual(status, 200)
        self.assertEqual(
            tree["spouse_pairs"],
            [{"first": "TestPersonH", "second": "TestPersonK"}],
        )

        status, tree = self.request(
            "POST",
            "/api/family-tree",
            {
                "action": "remove",
                "parent": "TestPersonH",
                "child": "TestPersonK",
                "relation_type": "spouse",
            },
            origin=origin,
        )
        self.assertEqual(status, 200)
        self.assertEqual(tree["people"], [])
        self.assertEqual(tree["spouse_pairs"], [])

    def test_rejects_family_tree_cycles(self) -> None:
        origin = f"http://127.0.0.1:{self.server.server_port}"
        self.request(
            "POST",
            "/api/family-tree",
            {"action": "add", "parent": "TestPersonA", "child": "TestPersonB"},
            origin=origin,
        )
        self.request(
            "POST",
            "/api/family-tree",
            {"action": "add", "parent": "TestPersonB", "child": "TestPersonC"},
            origin=origin,
        )
        status, response = self.request(
            "POST",
            "/api/family-tree",
            {"action": "add", "parent": "TestPersonC", "child": "TestPersonA"},
            origin=origin,
        )

        self.assertEqual(status, 400)
        self.assertIn("ciclo", response["error"])

    def test_rejects_cycles_in_family_facts_from_chat(self) -> None:
        origin = f"http://127.0.0.1:{self.server.server_port}"
        self.app.update_family_relation("add", "TestPersonA", "TestPersonB")
        self.app.update_family_relation("add", "TestPersonB", "TestPersonC")

        status, response = self.request(
            "POST",
            "/api/chat",
            {
                "message": "TestPersonC è padre di TestPersonA.",
                "effort": "auto",
                "agent": "chat",
            },
            origin=origin,
        )

        self.assertEqual(status, 400)
        self.assertIn("ciclo", response["error"])

    def test_rejects_invalid_chat_settings(self) -> None:
        status, response = self.request(
            "POST",
            "/api/chat",
            {"message": "Ciao", "effort": "impossibile"},
            origin=f"http://127.0.0.1:{self.server.server_port}",
        )

        self.assertEqual(status, 400)
        self.assertIn("Livello di impegno non valido", response["error"])


if __name__ == "__main__":
    unittest.main()
