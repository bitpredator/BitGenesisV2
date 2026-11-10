import base64
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bitgenesis.__main__ import main, run_chat
from bitgenesis.family_tree import read_family_tree
from bitgenesis.generate import ContextLengthError
from bitgenesis.tokenizer import BPETokenizer


class RunChatTests(unittest.TestCase):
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

    def test_welcome_banner_reports_missing_model(self) -> None:
        output: list[str] = []

        run_chat(
            input_fn=lambda _prompt: "esci",
            output_fn=output.append,
            model_path=Path("missing/model.pt"),
            tokenizer_path=Path("missing/tokenizer.json"),
        )

        self.assertIn("BITGENESIS", "\n".join(output))
        self.assertIn(
            f"  |{'File modello: non trovati'.center(52)}|",
            output,
        )
        self.assertIn(
            f"  |{'Risposte sperimentali: possono essere imprecise.'.center(52)}|",
            output,
        )
        self.assertIn(
            f"  |{'/compact riassume i turni precedenti.'.center(52)}|",
            output,
        )
        self.assertTrue(
            any(
                "/impegno auto|minimo|medio|alto cambia il livello." in line
                for line in output
            )
        )
        self.assertEqual(output[-1], "  BitGenesis > A presto!")

    def test_chat_saves_explicit_family_relations_and_shows_tree(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            tree_path = Path(temp_dir) / "AlberoGenealogico.json"
            messages = iter(
                [
                    "TestPersonB è figlio di TestPersonA.",
                    "/albero mostra",
                    "esci",
                ]
            )
            output: list[str] = []

            run_chat(
                input_fn=lambda _prompt: next(messages),
                output_fn=output.append,
                family_tree_path=tree_path,
            )
            self.assertTrue(tree_path.is_file())
            self.assertFalse(tree_path.with_suffix(".svg").exists())
            self.assertIn(
                "  BitGenesis > Ho aggiunto 1 relazione genealogica esplicita. "
                "Dati protetti localmente.",
                output,
            )
            response = "\n".join(output)
            self.assertIn(
                "Albero genealogico caricato; per privacy, "
                "nomi e relazioni non vengono mostrati in output.",
                response,
            )
            self.assertNotIn("TestPersonA", response)
            self.assertNotIn("TestPersonB", response)
            self.assertNotIn(b"TestPerson", tree_path.read_bytes())
            self.assertEqual(
                read_family_tree(tree_path)["parent_child"],
                [{"parent": "TestPersonA", "child": "TestPersonB"}],
            )

    def test_chat_saves_sibling_relationships_and_shows_tree(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            tree_path = Path(temp_dir) / "AlberoGenealogico.json"
            messages = iter(
                [
                    "TestPersonA e TestPersonB sono fratelli.",
                    "/albero mostra",
                    "esci",
                ]
            )
            output: list[str] = []

            run_chat(
                input_fn=lambda _prompt: next(messages),
                output_fn=output.append,
                family_tree_path=tree_path,
            )

            self.assertTrue(tree_path.is_file())
            self.assertFalse(tree_path.with_suffix(".svg").exists())
            response = "\n".join(output)
            self.assertNotIn("TestPersonA", response)
            self.assertNotIn("TestPersonB", response)
            self.assertNotIn(b"TestPerson", tree_path.read_bytes())
            self.assertEqual(
                read_family_tree(tree_path)["sibling_pairs"],
                [{"first": "TestPersonA", "second": "TestPersonB"}],
            )

    def test_chat_saves_spouse_relationships_and_shows_tree(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            tree_path = Path(temp_dir) / "AlberoGenealogico.json"
            messages = iter(
                [
                    "TestPersonH e TestPersonK sono marito e moglie",
                    "/albero mostra",
                    "esci",
                ]
            )
            output: list[str] = []

            run_chat(
                input_fn=lambda _prompt: next(messages),
                output_fn=output.append,
                family_tree_path=tree_path,
            )

            self.assertTrue(tree_path.is_file())
            self.assertFalse(tree_path.with_suffix(".svg").exists())
            response = "\n".join(output)
            self.assertNotIn("TestPersonH", response)
            self.assertNotIn("TestPersonK", response)
            self.assertNotIn(b"TestPerson", tree_path.read_bytes())
            self.assertEqual(
                read_family_tree(tree_path)["spouse_pairs"],
                [{"first": "TestPersonH", "second": "TestPersonK"}],
            )

    def test_reports_missing_model_and_exits_in_italian(self) -> None:
        messages = iter(["Ciao BitGenesis", " esci "])
        output: list[str] = []

        run_chat(input_fn=lambda _prompt: next(messages), output_fn=output.append)

        self.assertIn("File modello: non trovati", "\n".join(output))
        self.assertIn(
            "  BitGenesis > Modello non disponibile. Addestrami prima con "
            "'python -m bitgenesis.train --data-format conversations'.",
            output,
        )
        self.assertEqual(output[-1], "  BitGenesis > A presto!")

    def test_self_introduction_works_without_a_trained_model(self) -> None:
        messages = iter(["Presentati.", "esci"])
        output: list[str] = []

        with patch("bitgenesis.__main__.ConversationChat") as chat_class:
            run_chat(
                input_fn=lambda _prompt: next(messages),
                output_fn=output.append,
                model_path=Path("missing/model.pt"),
                tokenizer_path=Path("missing/tokenizer.json"),
            )

        self.assertTrue(any("Sono BitGenesis" in line for line in output))
        self.assertTrue(
            any("le mie risposte possono essere imprecise" in line for line in output)
        )
        self.assertFalse(any("Impegno:" in line for line in output))
        chat_class.assert_not_called()

    def test_license_question_works_without_a_trained_model(self) -> None:
        messages = iter(["Su che licenza è distribuito BitGenesis?", "esci"])
        output: list[str] = []

        with patch("bitgenesis.__main__.ConversationChat") as chat_class:
            run_chat(
                input_fn=lambda _prompt: next(messages),
                output_fn=output.append,
                model_path=Path("missing/model.pt"),
                tokenizer_path=Path("missing/tokenizer.json"),
            )

        self.assertIn(
            "BitGenesis è distribuito con licenza MIT.",
            "\n".join(output),
        )
        self.assertFalse(any("Modello non disponibile" in line for line in output))
        chat_class.assert_not_called()

    def test_bitpredator_profile_works_without_a_trained_model(self) -> None:
        messages = iter(["Cosa sai dirmi su Bitpredator?", "esci"])
        output: list[str] = []

        with patch("bitgenesis.__main__.ConversationChat") as chat_class:
            run_chat(
                input_fn=lambda _prompt: next(messages),
                output_fn=output.append,
                model_path=Path("missing/model.pt"),
                tokenizer_path=Path("missing/tokenizer.json"),
            )

        response = "\n".join(output)
        self.assertIn("Bitpredator ne è il creatore.", response)
        self.assertIn("https://www.twitch.tv/bitpredator", response)
        self.assertIn("https://github.com/bitpredator", response)
        self.assertFalse(any("Modello non disponibile" in line for line in output))
        chat_class.assert_not_called()

    def test_answers_strong_local_matches_without_a_trained_model(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            corpus_dir = Path(temp_dir)
            (corpus_dir / "profile.txt").write_text(
                "Bitpredator lavora con Python e sviluppa software.",
                encoding="utf-8",
            )
            messages = iter(["Con quali strumenti lavora Bitpredator?", "esci"])
            output: list[str] = []

            with patch("bitgenesis.__main__.ConversationChat") as chat_class:
                run_chat(
                    input_fn=lambda _prompt: next(messages),
                    output_fn=output.append,
                    model_path=Path("missing/model.pt"),
                    tokenizer_path=Path("missing/tokenizer.json"),
                    knowledge_directory=corpus_dir,
                )

        response = "\n".join(output)
        self.assertIn("[profile.txt:p1]", response)
        self.assertIn("Python", response)
        self.assertFalse(any("Modello non disponibile" in line for line in output))
        chat_class.assert_not_called()

    def test_coding_self_introduction_describes_its_limits(self) -> None:
        messages = iter(["/agente coding", "Chi sei?", "esci"])
        output: list[str] = []

        with patch("bitgenesis.__main__.ConversationChat") as chat_class:
            run_chat(
                input_fn=lambda _prompt: next(messages),
                output_fn=output.append,
                model_path=Path("missing/model.pt"),
                tokenizer_path=Path("missing/tokenizer.json"),
            )

        self.assertTrue(any("profilo Coding" in line for line in output))
        self.assertTrue(
            any("Non eseguo programmi o test" in line for line in output)
        )
        chat_class.assert_not_called()

    def test_standalone_greeting_gets_a_deterministic_reply(self) -> None:
        messages = iter(["Ciao", "esci"])
        output: list[str] = []

        with (
            patch.object(Path, "is_file", return_value=True),
            patch("bitgenesis.__main__.ConversationChat") as chat_class,
        ):
            run_chat(
                input_fn=lambda _prompt: next(messages),
                output_fn=output.append,
                model_path=Path("model.pt"),
                tokenizer_path=Path("tokenizer.json"),
            )

        self.assertIn(
            "  BitGenesis > Ciao! Sono BitGenesis. Come posso aiutarti?",
            output,
        )
        self.assertFalse(any("Impegno:" in line for line in output))
        chat_class.assert_not_called()

    def test_greeting_with_a_follow_up_question_still_uses_the_model(self) -> None:
        messages = iter(["Ciao, come puoi aiutarmi?", "esci"])
        output: list[str] = []

        with (
            patch.object(Path, "is_file", return_value=True),
            patch("bitgenesis.__main__.ConversationChat") as chat_class,
        ):
            chat_class.return_value.reply.return_value = "Risposta del modello."
            run_chat(
                input_fn=lambda _prompt: next(messages),
                output_fn=output.append,
                model_path=Path("model.pt"),
                tokenizer_path=Path("tokenizer.json"),
            )

        chat_class.assert_called_once_with(Path("model.pt"), Path("tokenizer.json"))
        self.assertIn("  BitGenesis > Risposta del modello.", output)

    def test_english_message_sets_response_language_for_the_model(self) -> None:
        messages = iter(["How do I organize my work?", "exit"])
        output: list[str] = []

        with (
            patch.object(Path, "is_file", return_value=True),
            patch("bitgenesis.__main__.ConversationChat") as chat_class,
        ):
            chat_class.return_value.reply.return_value = "A reply."
            run_chat(
                input_fn=lambda _prompt: next(messages),
                output_fn=output.append,
                model_path=Path("model.pt"),
                tokenizer_path=Path("tokenizer.json"),
            )

        prompt = chat_class.return_value.reply.call_args.args[0]
        self.assertIn("How do I organize my work?", prompt)
        self.assertIn("reply in English", prompt)
        self.assertIn(
            (
                "Rule: address the user as User.",
                "I will call you User.",
            ),
            chat_class.return_value.reply.call_args.args[1],
        )

    def test_generates_replies_using_local_model_paths(self) -> None:
        messages = iter([" Ciao, BitGenesis! ", "esci"])
        output: list[str] = []
        model_path = Path("models/bitgenesis.pt")
        tokenizer_path = Path("models/tokenizer.json")
        history_snapshots: list[list[tuple[str, str]]] = []

        with (
            patch.object(Path, "is_file", return_value=True),
            patch("bitgenesis.__main__.ConversationChat") as chat_class,
        ):
            chat = chat_class.return_value
            chat.reply.return_value = "Salve!"
            chat.reply.side_effect = lambda *args, **_kwargs: (
                history_snapshots.append(list(args[1])) or "Salve!"
            )
            run_chat(
                input_fn=lambda _prompt: next(messages),
                output_fn=output.append,
                model_path=model_path,
                tokenizer_path=tokenizer_path,
                max_new_tokens=12,
                temperature=0.7,
            )
            self.assertIn("File modello: presenti", "\n".join(output))
            self.assertIn(
                f"  |{'Il nome usato dipende dalla lingua del messaggio.'.center(52)}|",
                output,
            )
            chat_class.assert_called_once_with(model_path, tokenizer_path)
            chat.reply.assert_called_once()
            self.assertIn(
                "Ciao, BitGenesis!",
                chat.reply.call_args.args[0],
            )
            self.assertIn(
                "rispondi in italiano",
                chat.reply.call_args.args[0],
            )
            self.assertEqual(
                {key: value for key, value in chat.reply.call_args.kwargs.items()},
                {"max_new_tokens": 3, "temperature": 0.7},
            )
        self.assertEqual(
            history_snapshots,
            [[
                (
                    "Regola: chiama l'utente Utente.",
                    "Ti chiamerò Utente.",
                )
            ]],
        )
        self.assertIn("  BitGenesis > Salve!", output)

    def test_augments_chat_prompt_with_relevant_local_sources(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            corpus_dir = Path(temp_dir)
            source = corpus_dir / "profile.txt"
            source.write_text(
                "Bitpredator è il creatore di BitGenesis e ama Python.",
                encoding="utf-8",
            )
            messages = iter(["Raccontami qualcosa su Bitpredator?", "esci"])
            output: list[str] = []

            with (
                patch.object(Path, "is_file", return_value=True),
                patch("bitgenesis.__main__.ConversationChat") as chat_class,
            ):
                chat = chat_class.return_value
                chat.tokenizer = BPETokenizer.train(
                    [source.read_text(encoding="utf-8")],
                    vocab_size=256,
                )
                chat.model.config.context_length = 2048
                chat.reply.return_value = "Risposta basata sul corpus."
                run_chat(
                    input_fn=lambda _prompt: next(messages),
                    output_fn=output.append,
                    model_path=Path("model.pt"),
                    tokenizer_path=Path("tokenizer.json"),
                    knowledge_directory=corpus_dir,
                )

            prompt = chat.reply.call_args.args[0]
            self.assertIn("[profile.txt:p1]", prompt)
            self.assertIn("Bitpredator è il creatore di BitGenesis", prompt)

    def test_passes_previous_turns_as_context_for_next_reply(self) -> None:
        messages = iter(["Ciao, come stai?", "Come ti chiami?", "esci"])
        output: list[str] = []
        history_snapshots: list[list[tuple[str, str]]] = []

        with (
            patch.object(Path, "is_file", return_value=True),
            patch("bitgenesis.__main__.ConversationChat") as chat_class,
        ):
            chat = chat_class.return_value

            def reply_with_history(
                _prompt: str,
                history: list[tuple[str, str]],
                **_kwargs: object,
            ) -> str:
                history_snapshots.append(list(history))
                return ("Salve!", "Sono BitGenesis.")[len(history_snapshots) - 1]

            chat.reply.side_effect = reply_with_history
            run_chat(
                input_fn=lambda _prompt: next(messages),
                output_fn=output.append,
                model_path=Path("model.pt"),
                tokenizer_path=Path("tokenizer.json"),
            )

        chat_class.assert_called_once_with(Path("model.pt"), Path("tokenizer.json"))
        self.assertEqual(chat.reply.call_count, 2)
        local_identity = (
            "Regola: chiama l'utente Utente.",
            "Ti chiamerò Utente.",
        )
        self.assertEqual(
            history_snapshots,
            [[local_identity], [("Ciao, come stai?", "Salve!"), local_identity]],
        )
        self.assertIn("  BitGenesis > Sono BitGenesis.", output)

    def test_auto_effort_scales_generation_for_request_complexity(self) -> None:
        messages = iter(["Grazie", "Come stai?", "Spiegami la differenza", "esci"])
        output: list[str] = []

        with (
            patch.object(Path, "is_file", return_value=True),
            patch("bitgenesis.__main__.ConversationChat") as chat_class,
        ):
            chat = chat_class.return_value
            chat.reply.return_value = "Risposta."
            run_chat(
                input_fn=lambda _prompt: next(messages),
                output_fn=output.append,
                model_path=Path("model.pt"),
                tokenizer_path=Path("tokenizer.json"),
                max_new_tokens=80,
            )

        self.assertEqual(
            [
                call.kwargs["max_new_tokens"]
                for call in chat.reply.call_args_list
            ],
            [20, 80, 160],
        )
        self.assertTrue(any("minimo (automatico)" in line for line in output))
        self.assertTrue(any("medio (automatico)" in line for line in output))
        self.assertTrue(any("alto (automatico)" in line for line in output))

    def test_effort_command_changes_and_reports_chat_mode(self) -> None:
        messages = iter(["/impegno alto", "Grazie", "/impegno", "esci"])
        output: list[str] = []

        with (
            patch.object(Path, "is_file", return_value=True),
            patch("bitgenesis.__main__.ConversationChat") as chat_class,
        ):
            chat_class.return_value.reply.return_value = "Salve."
            run_chat(
                input_fn=lambda _prompt: next(messages),
                output_fn=output.append,
                model_path=Path("model.pt"),
                tokenizer_path=Path("tokenizer.json"),
            )

        self.assertEqual(
            chat_class.return_value.reply.call_args.kwargs["max_new_tokens"],
            160,
        )
        self.assertIn("  BitGenesis > Impegno impostato: alto.", output)
        self.assertIn(
            "  BitGenesis > Impegno attuale: alto. "
            "Usa /impegno auto|minimo|medio|alto per cambiarlo.",
            output,
        )

    def test_agent_command_switches_between_chat_and_coding_profiles(self) -> None:
        messages = iter(
            [
                "/agente",
                "/agente coding",
                "Scrivi una funzione Python.",
                "/agente chat",
                "Grazie",
                "/agente automatico",
                "esci",
            ]
        )
        output: list[str] = []
        calls: list[
            tuple[str, list[tuple[str, str]], dict[str, object]]
        ] = []

        with (
            patch.object(Path, "is_file", return_value=True),
            patch("bitgenesis.__main__.ConversationChat") as chat_class,
        ):
            chat = chat_class.return_value

            def record_reply(
                prompt: str,
                history: list[tuple[str, str]],
                **kwargs: object,
            ) -> str:
                calls.append((prompt, list(history), kwargs))
                return "Risposta."

            chat.reply.side_effect = record_reply
            run_chat(
                input_fn=lambda _prompt: next(messages),
                output_fn=output.append,
                model_path=Path("model.pt"),
                tokenizer_path=Path("tokenizer.json"),
            )

        self.assertIn(
            "  BitGenesis > Agente attuale: chat. "
            "Usa /agente chat oppure /agente coding per cambiarlo.",
            output,
        )
        self.assertIn("  BitGenesis > Agente impostato: coding.", output)
        self.assertIn("  BitGenesis > Agente impostato: chat.", output)
        self.assertIn(
            "  BitGenesis > Agente non valido. Usa "
            "/agente chat oppure /agente coding.",
            output,
        )
        self.assertIn("Istruzioni per l'agente coding:", calls[0][0])
        self.assertIn("chiedi chiarimenti", calls[0][0])
        self.assertIn("test non eseguiti", calls[0][0])
        self.assertIn("Scrivi una funzione Python.", calls[0][0])
        self.assertIn("Grazie", calls[1][0])
        self.assertIn("rispondi in italiano", calls[1][0])
        self.assertEqual(
            calls[1][1][0],
            ("Scrivi una funzione Python.", "Risposta."),
        )
        self.assertEqual(
            calls[0][2],
            {"max_new_tokens": 160, "temperature": 1.0},
        )

    def test_genesis_command_updates_and_shows_project_instructions(self) -> None:
        messages = iter(
            [
                "/genesis aggiungi Usa Python 3.11.",
                "/genesis aggiungi Scrivi test.",
                "/genesis mostra",
                "Grazie",
                "esci",
            ]
        )
        output: list[str] = []
        prompt_contexts: list[tuple[str, list[tuple[str, str]], dict[str, object]]] = []

        with (
            tempfile.TemporaryDirectory() as temp_dir,
            patch.object(Path, "is_file", return_value=True),
            patch("bitgenesis.__main__.ConversationChat") as chat_class,
        ):
            genesis_path = Path(temp_dir) / "Genesis.md"
            chat = chat_class.return_value

            def record_prompt(
                prompt: str,
                history: list[tuple[str, str]],
                **kwargs: object,
            ) -> str:
                prompt_contexts.append((prompt, list(history), kwargs))
                return "Ciao."

            chat.reply.side_effect = record_prompt
            run_chat(
                input_fn=lambda _prompt: next(messages),
                output_fn=output.append,
                model_path=Path("model.pt"),
                tokenizer_path=Path("tokenizer.json"),
                genesis_path=genesis_path,
            )

            self.assertEqual(
                genesis_path.read_text(encoding="utf-8"),
                "# Istruzioni permanenti per BitGenesis\n\n"
                "Usa Python 3.11.\n\nScrivi test.\n",
            )

        self.assertIn(
            f"  BitGenesis > Istruzioni aggiunte in {genesis_path}.",
            output,
        )
        self.assertTrue(
            any("Usa Python 3.11.\n\nScrivi test." in line for line in output)
        )
        self.assertEqual(
            [context[0] for context in prompt_contexts],
            [
                "Istruzioni permanenti del progetto da Genesis.md:\n"
                "Usa Python 3.11.\n\nScrivi test.\n\n"
                "Grazie\n\n"
                "rispondi in italiano."
            ],
        )
        self.assertEqual(
            prompt_contexts[0][1],
            [
                (
                    "Regola: chiama l'utente Utente.",
                    "Ti chiamerò Utente.",
                )
            ],
        )
        self.assertEqual(
            prompt_contexts[0][2],
            {"max_new_tokens": 20, "temperature": 1.0},
        )

    def test_saves_explicit_work_preferences_and_displays_them(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            messages = iter(
                [
                    "Preferisco risposte brevi e passaggi numerati.",
                    "/preferenze mostra",
                    "esci",
                ]
            )
            output: list[str] = []
            preferences_path = Path(temp_dir) / "Preferenze.md"

            run_chat(
                input_fn=lambda _prompt: next(messages),
                output_fn=output.append,
                preferences_path=preferences_path,
            )

            self.assertEqual(
                preferences_path.read_text(encoding="utf-8"),
                "# Preferenze di lavoro dell'utente\n\n"
                "- Preferisco risposte brevi e passaggi numerati.\n",
            )
            self.assertIn(
                "  BitGenesis > Ho salvato questa preferenza di lavoro.",
                output,
            )
            self.assertTrue(
                any(
                    "Preferenze in" in line
                    and "- Preferisco risposte brevi e passaggi numerati."
                    in line
                    for line in output
                )
            )

    def test_includes_saved_work_preferences_in_model_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            messages = iter(["Come organizzo questa attività?", "esci"])
            output: list[str] = []
            preferences_path = Path(temp_dir) / "Preferenze.md"
            preferences_path.write_text(
                "# Preferenze di lavoro dell'utente\n\n"
                "- Preferisco risposte brevi.\n",
                encoding="utf-8",
            )

            with (
                patch.object(Path, "is_file", return_value=True),
                patch("bitgenesis.__main__.ConversationChat") as chat_class,
                patch(
                    "bitgenesis.__main__.LocalKnowledgeBase.from_directory"
                ) as knowledge_base_factory,
            ):
                chat_class.return_value.reply.return_value = "Risposta."
                knowledge_base_factory.return_value.answer_from_sources.return_value = (
                    None
                )
                run_chat(
                    input_fn=lambda _prompt: next(messages),
                    output_fn=output.append,
                    model_path=Path("model.pt"),
                    tokenizer_path=Path("tokenizer.json"),
                    preferences_path=preferences_path,
                )

            prompt = chat_class.return_value.reply.call_args.args[0]
            self.assertIn("Preferenze di lavoro dell'utente", prompt)
            self.assertIn("- Preferisco risposte brevi.", prompt)

    def test_genesis_replace_replaces_previous_instructions(self) -> None:
        messages = iter(
            [
                "/genesis aggiungi Usa Python.",
                "/genesis sostituisci Rispondi in italiano.",
                "/genesis mostra",
                "esci",
            ]
        )
        output: list[str] = []

        with tempfile.TemporaryDirectory() as temp_dir:
            genesis_path = Path(temp_dir) / "Genesis.md"
            run_chat(
                input_fn=lambda _prompt: next(messages),
                output_fn=output.append,
                genesis_path=genesis_path,
            )

            self.assertEqual(
                genesis_path.read_text(encoding="utf-8"),
                "# Istruzioni permanenti per BitGenesis\n\n"
                "Rispondi in italiano.\n",
            )
        self.assertIn("Rispondi in italiano.", "\n".join(output))
        self.assertNotIn("Usa Python.", "\n".join(output))

    def test_ordinary_chat_does_not_modify_genesis_file(self) -> None:
        messages = iter(["Ricorda di usare Python.", "esci"])
        output: list[str] = []

        with tempfile.TemporaryDirectory() as temp_dir:
            genesis_path = Path(temp_dir) / "Genesis.md"
            run_chat(
                input_fn=lambda _prompt: next(messages),
                output_fn=output.append,
                genesis_path=genesis_path,
            )

        self.assertFalse(genesis_path.exists())
        self.assertIn("Modello non disponibile.", "\n".join(output))

    def test_local_user_name_is_fixed_in_context(self) -> None:
        messages = iter(["Ciao, come stai?", "Come mi chiamo?", "esci"])
        output: list[str] = []
        history_snapshots: list[list[tuple[str, str]]] = []

        with (
            patch.object(Path, "is_file", return_value=True),
            patch("bitgenesis.__main__.ConversationChat") as chat_class,
        ):
            chat = chat_class.return_value

            def reply_with_history(
                _prompt: str,
                history: list[tuple[str, str]],
                **_kwargs: object,
            ) -> str:
                history_snapshots.append(list(history))
                return "Ciao, Utente!"

            chat.reply.side_effect = reply_with_history
            run_chat(
                input_fn=lambda _prompt: next(messages),
                output_fn=output.append,
                model_path=Path("model.pt"),
                tokenizer_path=Path("tokenizer.json"),
            )

        local_identity = (
            "Regola: chiama l'utente Utente.",
            "Ti chiamerò Utente.",
        )
        self.assertEqual(
            history_snapshots[0],
            [local_identity],
        )
        self.assertEqual(
            history_snapshots[1],
            [
                ("Ciao, come stai?", "Ciao, Utente!"),
                local_identity,
            ],
        )

    def test_compact_previews_summary_and_applies_it_after_confirmation(self) -> None:
        messages = iter(["Ciao, come stai?", "Come stai?", "/compact", "s", "E poi?", "esci"])
        output: list[str] = []
        history_snapshots: list[list[tuple[str, str]]] = []
        compact_snapshots: list[list[tuple[str, str]]] = []

        with (
            patch.object(Path, "is_file", return_value=True),
            patch("bitgenesis.__main__.ConversationChat") as chat_class,
        ):
            chat = chat_class.return_value
            def compact_history(
                history: list[tuple[str, str]],
            ) -> tuple[str, list[tuple[str, str]], int]:
                compact_snapshots.append(list(history))
                summary = "L'utente ha salutato."
                return (
                    summary,
                    [
                        ("Riassunto della conversazione precedente", summary),
                        history[-1],
                    ],
                    1,
                )

            chat.compact.side_effect = compact_history
            chat.reply.side_effect = lambda _prompt, history, **_kwargs: (
                history_snapshots.append(list(history))
                or ("Salve", "Sto bene", "Continuiamo")[len(history_snapshots) - 1]
            )

            run_chat(
                input_fn=lambda _prompt: next(messages),
                output_fn=output.append,
                model_path=Path("model.pt"),
                tokenizer_path=Path("tokenizer.json"),
            )

        self.assertEqual(
            compact_snapshots,
            [[("Ciao, come stai?", "Salve"), ("Come stai?", "Sto bene")]],
        )
        self.assertEqual(
            history_snapshots[-1],
            [
                ("Riassunto della conversazione precedente", "L'utente ha salutato."),
                ("Come stai?", "Sto bene"),
                (
                    "Regola: chiama l'utente Utente.",
                    "Ti chiamerò Utente.",
                ),
            ],
        )
        self.assertTrue(
            any("1 scambio riassunto, 1 recenti mantenuti" in line for line in output)
        )

    def test_compact_cancel_keeps_original_history(self) -> None:
        messages = iter(["Ciao, come stai?", "Come stai?", "/compact", "n", "E poi?", "esci"])
        output: list[str] = []
        history_snapshots: list[list[tuple[str, str]]] = []

        with (
            patch.object(Path, "is_file", return_value=True),
            patch("bitgenesis.__main__.ConversationChat") as chat_class,
        ):
            chat = chat_class.return_value

            def reply_with_history(
                _prompt: str,
                history: list[tuple[str, str]],
                **_kwargs: object,
            ) -> str:
                history_snapshots.append(list(history))
                return ("Salve", "Sto bene", "Continuiamo")[
                    len(history_snapshots) - 1
                ]

            chat.reply.side_effect = reply_with_history
            chat.compact.return_value = (
                "Riepilogo proposto",
                [("Riassunto", "Riepilogo proposto"), ("Come stai?", "Sto bene")],
                1,
            )
            run_chat(
                input_fn=lambda _prompt: next(messages),
                output_fn=output.append,
                model_path=Path("model.pt"),
                tokenizer_path=Path("tokenizer.json"),
            )

        self.assertEqual(
            history_snapshots[-1],
            [
                ("Ciao, come stai?", "Salve"),
                ("Come stai?", "Sto bene"),
                (
                    "Regola: chiama l'utente Utente.",
                    "Ti chiamerò Utente.",
                ),
            ],
        )
        self.assertIn(
            "  BitGenesis > Compattazione annullata; cronologia invariata.",
            output,
        )

    def test_reports_overlong_message_without_ending_the_chat(self) -> None:
        messages = iter(["messaggio troppo lungo", "esci"])
        output: list[str] = []

        with (
            patch.object(Path, "is_file", return_value=True),
            patch("bitgenesis.__main__.ConversationChat") as chat_class,
        ):
            chat = chat_class.return_value
            chat.reply.side_effect = ContextLengthError("Messaggio troppo lungo.")
            run_chat(
                input_fn=lambda _prompt: next(messages),
                output_fn=output.append,
                model_path=Path("model.pt"),
                tokenizer_path=Path("tokenizer.json"),
            )

        self.assertIn("  BitGenesis > Messaggio troppo lungo.", output)
        self.assertEqual(output[-1], "  BitGenesis > A presto!")

    def test_reports_missing_checkpoint_files_without_attempting_generation(
        self,
    ) -> None:
        messages = iter(["Ciao", "esci"])
        output: list[str] = []

        with patch("bitgenesis.__main__.ConversationChat") as chat_class:
            run_chat(
                input_fn=lambda _prompt: next(messages),
                output_fn=output.append,
                model_path=Path("missing/model.pt"),
                tokenizer_path=Path("missing/tokenizer.json"),
            )

        chat_class.assert_not_called()
        self.assertIn(
            "  BitGenesis > Modello non disponibile. Addestrami prima con "
            "'python -m bitgenesis.train --data-format conversations'.",
            output,
        )

    def test_empty_messages_are_ignored_and_exit_commands_are_case_insensitive(
        self,
    ) -> None:
        messages = iter(["  ", "QUIT"])
        output: list[str] = []

        run_chat(input_fn=lambda _prompt: next(messages), output_fn=output.append)

        self.assertEqual(output[-1], "  BitGenesis > A presto!")

    def test_end_of_input_exits_cleanly(self) -> None:
        output: list[str] = []

        def end_input(_prompt: str) -> str:
            raise EOFError

        run_chat(input_fn=end_input, output_fn=output.append)

        self.assertEqual(output[-1], "  BitGenesis > A presto!")

    def test_main_loads_configuration_before_starting_chat(self) -> None:
        with (
            patch("bitgenesis.__main__.load_config") as load_config,
            patch("bitgenesis.__main__.run_chat") as run_chat_mock,
        ):
            load_config.return_value.models_dir = Path("local/models")
            load_config.return_value.datasets_dir = Path("local/datasets")
            load_config.return_value.generation.max_new_tokens = 12
            load_config.return_value.generation.temperature = 0.6
            main([])

        load_config.assert_called_once_with()
        run_chat_mock.assert_called_once_with(
            model_path=Path("local/models/bitgenesis.pt"),
            tokenizer_path=Path("local/models/tokenizer.json"),
            max_new_tokens=12,
            temperature=0.6,
            effort="auto",
            knowledge_directory=Path("local/datasets"),
        )

    def test_command_line_overrides_generation_settings(self) -> None:
        with (
            patch("bitgenesis.__main__.load_config") as load_config,
            patch("bitgenesis.__main__.run_chat") as run_chat_mock,
        ):
            load_config.return_value.models_dir = Path("local/models")
            load_config.return_value.datasets_dir = Path("local/datasets")
            load_config.return_value.generation.max_new_tokens = 12
            load_config.return_value.generation.temperature = 0.6
            main(
                [
                    "--max-new-tokens",
                    "24",
                    "--temperature",
                    "0.8",
                    "--effort",
                    "alto",
                ]
            )

        self.assertEqual(
            run_chat_mock.call_args.kwargs,
            {
                "model_path": Path("local/models/bitgenesis.pt"),
                "tokenizer_path": Path("local/models/tokenizer.json"),
                "max_new_tokens": 24,
                "temperature": 0.8,
                "effort": "alto",
                "knowledge_directory": Path("local/datasets"),
            },
        )

    def test_web_option_starts_the_local_browser_interface(self) -> None:
        with (
            patch("bitgenesis.__main__.load_config") as load_config,
            patch("bitgenesis.web.run_web_server") as run_web_server_mock,
        ):
            load_config.return_value.models_dir = Path("local/models")
            load_config.return_value.generation.max_new_tokens = 20
            load_config.return_value.generation.temperature = 0.8

            main(["--web", "--port", "8766", "--effort", "alto"])

        run_web_server_mock.assert_called_once_with(
            config=load_config.return_value,
            model_path=Path("local/models/bitgenesis.pt"),
            tokenizer_path=Path("local/models/tokenizer.json"),
            max_new_tokens=20,
            temperature=0.8,
            effort="alto",
            port=8766,
        )


if __name__ == "__main__":
    unittest.main()
