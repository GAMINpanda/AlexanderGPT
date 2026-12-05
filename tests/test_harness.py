import io
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SERVER_DIR = pathlib.Path(__file__).resolve().parents[1] / "server"
BENCHMARK_DIR = pathlib.Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(SERVER_DIR))
sys.path.insert(0, str(BENCHMARK_DIR))

import compact_chat as chat
import harness_context as context
import llama_runtime as runtime
import languages
import terminal_agent as agent
import benchmark_intent
import benchmark_task_spec
import benchmark_inference
from chat_memory import ChatMemory
from local_files import is_local_absolute, read_shared_file, validate_excerpts

ORIGINAL_CLASSIFY_INTENT = agent.Session.classify_intent


class TerminalAgentTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = pathlib.Path(temporary.name)
        self.source = self.root / "pricing.py"
        self.original = b"def discount_price(price, discount):\r\n    return price + discount\r\n"
        self.source.write_bytes(self.original)
        self.memory = ChatMemory(self.root / ".agent-test.sqlite3")
        self.session = agent.Session(agent.Workspace(self.root), None, self.memory, "test")
        self.hits = [({"name": self.source.name, "line": 1,
                       "text": self.original.decode().replace("\r\n", "\n")}, self.original)]
        self.classifier_patch = patch.object(
            agent.Session, "classify_intent", autospec=True, side_effect=self.fixture_intent,
        )
        self.classifier_patch.start()
        self.addCleanup(self.classifier_patch.stop)

    @staticmethod
    def fixture_intent(session, prompt, _diagnostic):
        """Give workflow tests fixed route decisions without depending on a live model."""
        folded = prompt.casefold()
        recent = session.memory.recent(session.conversation, 2)
        history = "\n".join(question + "\n" + reply for _, question, reply in recent).casefold()
        language = next((name for name in ("python", "c++", "c", "rust", "go", "java", "javascript", "typescript")
                         if name in folded), "")
        route = "ask"
        workspace_action = False
        workspace_lookup = "none"
        task = prompt
        question = ""
        if "something" in folded and ("implement" in folded or "useful" in folded):
            route, question = "clarify", "What should the program do?"
        elif "code fence" in folded:
            route = "ask"
        elif "```" in prompt and any(word in history for word in ("exercise", "leetcode", "practice")):
            route = "submit"
        elif "tell me about" in folded and "codebase" in folded:
            workspace_lookup = "overview"
        elif "codebase" in folded and any(word in folded for word in ("find", "where", "defined")):
            workspace_lookup = "search"
        elif any(word in folded for word in ("leetcode", "coding problems", "coding exercises", "interview prep")):
            route = "practice"
            if any(word in folded for word in ("skeleton", "starter file", "write the files", "create files")):
                workspace_action = True
        elif any(phrase in folded for phrase in (
            "implement some python code", "create the skeleton", "turn those into separate",
            "writing/creating the files", "write those exercise", "create skeletons",
            "create a file", "make the cli",
        )):
            route, workspace_action = "edit", True
            task = "Create " + (language or "") + " requested files using the request and recent context: " + prompt
        elif language and any(word in folded for word in ("workspace", "project", "folder")) and any(
                word in folded for word in ("write", "create", "add", "make", "build")):
            route, workspace_action = "edit", True
            task = "Implement the requested " + language + " change: " + prompt
        elif "create a program for my data" in folded:
            route, question = "clarify", "What should the program do, and what language should it use?"
        elif "where is" in folded and "defined" in folded:
            workspace_lookup = "search"
        return {
            "intent": route, "task": task, "question": question,
            "workspace_action": workspace_action, "workspace_lookup": workspace_lookup,
            "language": language, "add_test": False,
        }

    def test_language_registry_selects_python_provider_and_leaves_unknown_files_generic(self):
        self.assertIsInstance(languages.for_path("src/pricing.py"), languages.PythonLanguage)
        self.assertIsInstance(languages.for_path("types.pyi"), languages.PythonLanguage)
        self.assertIsInstance(languages.for_path("src/main.cpp"), languages.CppLanguage)
        self.assertIsInstance(languages.for_path("include/model.h"), languages.CppLanguage)
        self.assertIsNone(languages.for_path("src/app.js"))

    @unittest.skipUnless(shutil.which("git"), "Git is required for workspace language discovery")
    def test_workspace_language_profile_infers_languages_from_extensions_and_manifests(self):
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        (self.root / "Cargo.toml").write_text("[package]\nname = 'demo'\n", encoding="utf-8")
        (self.root / "src").mkdir()
        (self.root / "src" / "main.rs").write_text("fn main() {}\n", encoding="utf-8")
        profile = self.session.workspace.language_profile()
        self.assertIn("Rust: 1 files", profile)
        self.assertIn("Rust", profile)

    @unittest.skipUnless(shutil.which("git"), "Git is required for workspace search")
    def test_cpp_provider_finds_declarations_across_header_and_source(self):
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        header = self.root / "model.hpp"
        source = self.root / "model.cpp"
        header.write_text("int calculate_total(int subtotal, int tax);\n", encoding="utf-8")
        source.write_text(
            '#include "model.hpp"\nint calculate_total(int subtotal, int tax) {\n    return subtotal + tax;\n}\n',
            encoding="utf-8",
        )
        matches = self.session.workspace.search("calculate_total")
        self.assertEqual({item[0]["name"] for item in matches}, {"model.cpp", "model.hpp"})
        self.assertTrue(all(item[0].get("language") == "C/C++" for item in matches))
        self.assertTrue(all(item[0].get("definition") == "calculate_total" for item in matches))

    @unittest.skipUnless(shutil.which("git"), "Git is required for workspace search")
    def test_search_skips_language_provider_when_repository_has_no_matching_files(self):
        from unittest.mock import Mock
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        provider = Mock()
        provider.extensions = (".cpp", ".hpp")
        provider.search_globs = ("*.cpp", "*.hpp")
        with patch.object(agent, "language_providers", return_value=(provider,)):
            self.session.workspace.search("discount_price")
        provider.declaration_pattern.assert_not_called()

    def test_diagnosis_uses_workspace_evidence_and_enabled_web(self):
        research = {"evidence": [], "notes": "", "warning": ""}
        with patch.object(self.session.workspace, "search", return_value=self.hits) as search, \
             patch.object(chat, "run_research", return_value=research) as run_research, \
             patch.object(chat, "select_answer", return_value={"answer": "Check the subtraction at pricing.py:2."}) as answer:
            result = self.session.run("/diagnose undefined reference to discount_price", web=True)
        search.assert_called_once()
        self.assertTrue(run_research.call_args.args[3])
        self.assertIn("rank likely causes", answer.call_args.args[2])
        self.assertEqual(answer.call_args.args[0]["files"], [agent.numbered(self.hits[0][0])])
        self.assertIn("Check the subtraction", result["output"])

    def test_low_assistance_standalone_question_uses_router_answer(self):
        route = {
            "intent": "ask", "task": "", "question": "", "workspace_action": False,
            "workspace_lookup": "none", "language": "", "add_test": False,
            "direct_answer": "Binary search halves the search space each step, so it is O(log n); input must be sorted.",
            "direct_answer_confidence": 0.95,
        }
        self.session.selective_assistance = True
        with patch.object(self.session, "classify_intent", return_value=route), \
             patch.object(chat, "select_answer") as answer:
            result = self.session.run("Why is binary search O(log n)?")
        answer.assert_not_called()
        self.assertIn("halves the search space", result["output"])

    def test_high_assistance_estimate_keeps_normal_answer_path(self):
        route = {
            "intent": "ask", "task": "", "question": "", "workspace_action": False,
            "workspace_lookup": "none", "language": "", "add_test": False,
            "direct_answer": "", "direct_answer_confidence": 0.2,
        }
        self.session.selective_assistance = True
        with patch.object(self.session, "classify_intent", return_value=route), \
             patch.object(chat, "run_research", return_value={"evidence": [], "warning": ""}), \
             patch.object(chat, "select_answer", return_value={"answer": "A fuller answer."}) as answer:
            result = self.session.run("Explain a subtle algorithmic edge case.")
        answer.assert_called_once()
        self.assertIn("A fuller answer.", result["output"])

    def test_direct_answer_does_not_override_diagnose_route(self):
        route = {
            "intent": "diagnose", "task": "", "question": "", "workspace_action": False,
            "workspace_lookup": "none", "language": "", "add_test": False,
            "direct_answer": "A confident but unverified guess.", "direct_answer_confidence": 1.0,
        }
        self.session.selective_assistance = True
        with patch.object(self.session, "classify_intent", return_value=route), \
             patch.object(self.session.workspace, "search", return_value=self.hits), \
             patch.object(chat, "run_research", return_value={"evidence": [], "warning": ""}), \
             patch.object(chat, "select_answer", return_value={"answer": "Checked against supplied code."}) as answer:
            result = self.session.run("Diagnose the reported failure.")
        answer.assert_called_once()
        self.assertIn("Checked against supplied code.", result["output"])

    def test_workspace_lookup_blocks_confident_direct_answer(self):
        route = {
            "intent": "ask", "task": "", "question": "", "workspace_action": False,
            "workspace_lookup": "search", "language": "Python", "add_test": False,
            "direct_answer": "A confident but unverified guess.", "direct_answer_confidence": 1.0,
        }
        self.session.selective_assistance = True
        with patch.object(self.session, "classify_intent", return_value=route), \
             patch.object(self.session.workspace, "search", return_value=self.hits) as search, \
             patch.object(chat, "run_research", return_value={"evidence": [], "warning": ""}), \
             patch.object(agent, "source_answer_supported", return_value=True), \
             patch.object(chat, "select_answer", return_value={"answer": "The code is in pricing.py:1."}) as answer:
            result = self.session.run("Where is discount_price defined?")
        search.assert_called_once()
        answer.assert_called_once()
        self.assertIn("pricing.py:1", result["output"])

    def test_web_toggle_disables_direct_answer_shortcut(self):
        route = {
            "intent": "ask", "task": "", "question": "", "workspace_action": False,
            "workspace_lookup": "none", "language": "", "add_test": False,
            "direct_answer": "Short answer.", "direct_answer_confidence": 1.0,
        }
        self.session.selective_assistance = True
        with patch.object(self.session, "classify_intent", return_value=route), \
             patch.object(chat, "run_research", return_value={"evidence": [], "warning": ""}), \
             patch.object(chat, "select_answer", return_value={"answer": "Answer with web path."}) as answer:
            result = self.session.run("What changed recently in Python?", web=True)
        answer.assert_called_once()
        self.assertIn("Answer with web path.", result["output"])

    def test_selective_router_uses_extended_schema_only_when_enabled(self):
        intent = {"message": {"content": json.dumps({
            "intent": "ask", "task": "", "question": "", "direct_answer": "Short answer.",
            "direct_answer_confidence": 0.95, "workspace_action": False, "workspace_lookup": "none",
            "language": "", "add_test": False,
        })}}
        self.session.selective_assistance = True
        with patch.object(agent.Session, "classify_intent", ORIGINAL_CLASSIFY_INTENT), \
             patch.object(chat, "count_prompt", return_value=25), \
             patch.object(chat, "complete", return_value=(intent, {})) as complete:
            result = self.session.classify_intent("What is a stack?", context.Diagnostics())
        self.assertEqual(result["direct_answer"], "Short answer.")
        self.assertEqual(complete.call_args.kwargs["schema"], agent.SELECTIVE_INTENT_SCHEMA)

    def test_practice_submission_uses_recent_exercise_without_running_code(self):
        research = {"evidence": [], "notes": "", "warning": ""}
        with patch.object(chat, "run_research", return_value=research), \
             patch.object(chat, "select_answer", side_effect=[
                 {"answer": "Exercise 1: reverse a linked list."},
                 {"answer": "Your loop loses the previous node; test an empty list next."},
             ]) as answer:
            self.session.run("Could you generate a suite of coding problems about linked lists?")
            exercise_prompt = answer.call_args_list[0].args[2]
            self.assertIn("three programming exercises", exercise_prompt)
            self.assertIn("Do not include solutions", exercise_prompt)
            submission = "```cpp\nint* reverse(int* value) { return value; }\n```"
            result = self.session.run(submission)
        submission_prompt = answer.call_args_list[1].args[2]
        self.assertIn("most recent programming exercise", submission_prompt)
        self.assertIn(submission, submission_prompt)
        self.assertIn("Do not edit workspace files or claim to have executed", submission_prompt)
        self.assertIn("test an empty list next", result["output"])

    @unittest.skipUnless(shutil.which("git"), "Git is required for workspace search")
    def test_vague_empty_workspace_request_asks_before_creating_file(self):
        empty = self.root / "empty-cpp"
        empty.mkdir()
        subprocess.run(["git", "init", "-q", str(empty)], check=True)
        session = agent.Session(agent.Workspace(empty), None,
                               ChatMemory(empty / ".agent-test.sqlite3"), "clarify")
        with patch.object(chat, "complete") as complete:
            response = session.run("Please implement something in C++")
        self.assertIn("What should the program do?", response["output"])
        self.assertEqual(list(empty.glob("*.cpp")), [])
        complete.assert_not_called()

    def test_unregistered_language_keeps_generic_line_edit_path(self):
        source = b"export const amount = 1;\n"
        hits = [({"name": "app.js", "line": 1, "text": source.decode()}, source)]
        reply = {"message": {"content": json.dumps({
            "path": "app.js", "start": 1, "end": 1,
            "new": "export const amount = 2;", "note": "Update amount.",
        })}}
        with patch.object(chat, "count_prompt", return_value=20), \
             patch.object(chat, "complete", return_value=(reply, {})):
            self.session.propose("Update app.js.", hits, "")
        self.assertEqual(self.session.pending.updated, b"export const amount = 2;\n")

    def test_repository_lookup_retries_uncited_answers_with_one_source(self):
        hit = ({"name": "pricing.py", "line": 1, "text": self.original.decode().replace("\r\n", "\n")}, self.original)
        answers = [
            {"answer": "This is probably a Java discount handler."},
            {"answer": "discount_price is defined at pricing.py:1."},
        ]
        with patch.object(self.session.workspace, "search", return_value=[hit]), \
             patch.object(chat, "run_research", return_value={"evidence": [], "notes": "", "warning": ""}), \
             patch.object(chat, "select_answer", side_effect=answers) as select:
            result = self.session.run("Find the discount_price function in this codebase.")
        self.assertEqual(select.call_count, 2)
        self.assertIn("pricing.py:1", result["output"])

    def test_repository_lookup_falls_back_to_source_pointer_if_retry_is_ungrounded(self):
        hit = ({"name": "pricing.py", "line": 1, "text": self.original.decode().replace("\r\n", "\n"),
                "definition": "discount_price", "definition_line": 1, "language": "Python"}, self.original)
        answers = [{"answer": "An unrelated answer."}, {"answer": "Still no source citation."}]
        with patch.object(self.session.workspace, "search", return_value=[hit]), \
             patch.object(chat, "run_research", return_value={"evidence": [], "notes": "", "warning": ""}), \
             patch.object(chat, "select_answer", side_effect=answers):
            result = self.session.run("Find the discount_price function in this codebase.")
        self.assertIn("discount_price at pricing.py:1", result["output"])

    def propose(self, name="pricing.py"):
        reply = {"message": {"content": json.dumps({
            "path": name, "start": 2, "end": 2, "new": "    return price - discount", "note": "Fix discount.",
        })}}
        with patch.object(chat, "count_prompt", return_value=20), patch.object(chat, "complete", return_value=(reply, {})):
            return self.session.propose("Fix discount_price.", self.hits, "")

    def test_edits_require_matching_approval_and_preserve_line_endings(self):
        preview = self.propose()
        self.assertIn("+    return price - discount", preview)
        self.assertEqual(self.source.read_bytes(), self.original)
        with self.assertRaisesRegex(ValueError, "approval ID"):
            self.session.apply("wrong")
        self.session.apply(self.session.pending.id)
        self.assertEqual(self.source.read_bytes(), self.original.replace(b"+", b"-"))

    def test_rejects_stale_source_and_model_paths_outside_excerpts(self):
        with self.assertRaisesRegex(ValueError, "source shown"):
            self.propose(name="../pricing.py")
        self.propose()
        self.source.write_bytes(self.original + b"# another edit\r\n")
        with self.assertRaisesRegex(ValueError, "changed since preview"):
            self.session.apply(self.session.pending.id)
        self.assertTrue(self.source.read_bytes().endswith(b"# another edit\r\n"))
        self.assertIsNone(self.session.pending)

    @unittest.skipUnless(shutil.which("git"), "Git is required for workspace search")
    def test_search_uses_git_ignores_and_finds_symbols_without_inference(self):
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        (self.root / ".gitignore").write_text("ignored.py\n", encoding="utf-8")
        for name in ("ignored.py", ".env"):
            (self.root / name).write_text("discount_price", encoding="utf-8")
        with patch.object(chat, "complete") as complete:
            result = self.session.run("/search discount_price")["output"]
        complete.assert_not_called()
        self.assertIn("pricing.py:1", result)
        self.assertNotIn("ignored.py", result)
        self.assertNotIn(".env", result)
        (self.root / "README.md").write_text("Find the login handler in this codebase.", encoding="utf-8")
        (self.root / "routes.py").write_text("def login_handler(): pass\n", encoding="utf-8")
        hits = self.session.workspace.search("Find the login handler in this codebase", source_only=True)
        self.assertEqual([excerpt["name"] for excerpt, _ in hits], ["routes.py"])

    def test_retry_can_continue_after_each_failed_test(self):
        self.propose()
        self.session.apply(self.session.pending.id)
        self.session.test_command = [sys.executable, "-c", "print('expected 40'); raise SystemExit(1)"]
        self.assertIn("Test exit code 1", self.session.run("/test")["output"])
        with patch.object(self.session.workspace, "search", return_value=self.hits), \
             patch.object(self.session, "propose", side_effect=["Retry diff one", "Retry diff two"]) as propose:
            self.assertIn("Retry diff", self.session.run("/retry")["output"])
            self.session.pending = None
            self.assertIn("Retry diff two", self.session.run("/retry")["output"])
        self.assertEqual(propose.call_count, 2)
        propose.assert_called_with("Fix discount_price.", self.hits, "expected 40\n")

    def test_retry_stops_when_task_budget_is_exhausted(self):
        self.session.task_active = True
        self.session.task_calls = context.CALLS
        self.session.last_task = "Fix discount_price."
        self.session.last_failure = "expected 40"
        result = self.session.run("/retry")["output"]
        self.assertIn("Task repair budget exhausted", result)

    def test_invalid_edit_retries_once_with_validation_feedback(self):
        def draft(line):
            return {"message": {"content": json.dumps({
                "path": "pricing.py", "start": line, "end": line,
                "new": "    return price - discount", "note": "Fix discount.",
            })}}, {}

        replies = [draft(20), draft(2)]
        with patch.object(chat, "count_prompt", return_value=20), \
             patch.object(chat, "complete", side_effect=replies) as complete:
            self.session.propose("Fix the total.", self.hits, "")
        self.assertEqual(complete.call_count, 2)
        self.assertIn("Previous proposal rejected", complete.call_args.args[0][0]["content"])
        properties = complete.call_args.kwargs["schema"]["properties"]
        self.assertEqual(properties["path"]["enum"], ["pricing.py", ""])
        self.assertEqual(properties["start"]["enum"], [1, 2])
        self.assertEqual(self.source.read_bytes(), self.original)

    def test_validation_feedback_repeats_until_a_valid_proposal_within_budget(self):
        token = chat.DIAGNOSTICS.set(context.Diagnostics(call_limit=4, generated_limit=2048))
        try:
            with patch.object(context, "EXTRA", 2), patch.object(self.session, "draft", side_effect=[
                agent.ProposalError("bad range one"), agent.ProposalError("bad range two"), "valid proposal",
            ]) as draft:
                result = self.session.propose("Fix the total.", self.hits, "")
            self.assertEqual(result, "valid proposal")
            self.assertEqual(draft.call_count, 3)
            self.assertIn("bad range two", draft.call_args.args[3])
        finally:
            chat.DIAGNOSTICS.reset(token)

    def test_rejected_retry_proposal_is_recalled_on_the_next_retry(self):
        self.session.validation_failure = "Use a valid line range."
        self.session.rejected_proposal = '{"start": 20}'
        with patch.object(self.session, "draft", return_value="valid retry") as draft:
            result = self.session.propose("Fix the total.", self.hits, "test failure output")
        self.assertEqual(result, "valid retry")
        self.assertEqual(draft.call_args.args[3:], ("Use a valid line range.", '{"start": 20}', False))
        self.assertEqual(self.session.validation_failure, "")

    def test_code_repair_prompt_preserves_existing_test_expectations(self):
        prompt = agent.edit_instructions(False, False, "AssertionError: expected True", True)
        self.assertIn("Preserve the expectations of every existing test", prompt)
        self.assertIn("do not edit, remove, or weaken tests", prompt)

    def test_implementation_prompt_preserves_unchanged_behavior(self):
        prompt = agent.edit_instructions(False, False, "")
        self.assertIn("Preserve existing behavior, valid cases, error behavior, and tests", prompt)

    def test_natural_implementation_request_in_empty_repo_proposes_and_applies_new_file(self):
        empty = self.root / "empty-repo"
        empty.mkdir()
        subprocess.run(["git", "init", "-q", str(empty)], check=True)
        memory = ChatMemory(empty / ".agent-test.sqlite3")
        session = agent.Session(agent.Workspace(empty), None, memory, "fresh-repo")
        source = "def sort_list(values):\n    return sorted(values)\n"
        answer = {"message": {"content": json.dumps({
            "files": [{"path": "sort_list.py", "content": source}],
            "note": "Add a reusable list sorting function.",
        })}}
        request = "hello, this is a fresh repo. Could you please implement some python code to sort a list"
        with patch.object(session.workspace, "search", return_value=[]), \
             patch.object(session.workspace, "names", return_value=[]), \
             patch.object(chat, "count_prompt", return_value=40), \
             patch.object(chat, "complete", return_value=(answer, {})) as complete:
            result = session.run(request)["output"]
        target = empty / "sort_list.py"
        self.assertIn("Proposed 1 new file: sort_list.py", result)
        self.assertIn("Applied 1 file: sort_list.py", result)
        self.assertIn("+def sort_list", result)
        self.assertTrue(target.exists())
        self.assertEqual(complete.call_args.kwargs["schema"], agent.NEW_FILES_SCHEMA)
        self.assertEqual(target.read_text(encoding="utf-8"), source)

    @unittest.skipUnless(shutil.which("git"), "Git is required for workspace creation")
    def test_natural_non_python_request_creates_language_named_file(self):
        empty = self.root / "rust-workspace"
        empty.mkdir()
        subprocess.run(["git", "init", "-q", str(empty)], check=True)
        session = agent.Session(agent.Workspace(empty), None,
                                ChatMemory(empty / ".agent-test.sqlite3"), "rust-create")
        rust = "fn list_files() -> Vec<String> { Vec::new() }\n"
        reply = {"message": {"content": json.dumps({
            "files": [{"path": "src/list_files.rs", "content": rust}],
            "note": "Add the requested Rust function.",
        })}}
        (empty / "src").mkdir()
        with patch.object(session.workspace, "search", return_value=[]), \
             patch.object(session.workspace, "names", return_value=[]), \
             patch.object(chat, "count_prompt", return_value=24), \
             patch.object(chat, "complete", return_value=(reply, {})) as complete:
            result = session.run("Please write a Rust file in this workspace that lists project files.")
        self.assertEqual(complete.call_args.kwargs["schema"], agent.NEW_FILES_SCHEMA)
        self.assertIn("Applied 1 file: src/list_files.rs", result["output"])
        self.assertEqual((empty / "src" / "list_files.rs").read_text(encoding="utf-8"), rust)

    @unittest.skipUnless(shutil.which("git"), "Git is required for workspace creation")
    def test_practice_followup_creates_multiple_workspace_files_from_history(self):
        empty = self.root / "interview-practice"
        empty.mkdir()
        subprocess.run(["git", "init", "-q", str(empty)], check=True)
        session = agent.Session(agent.Workspace(empty), None,
                                ChatMemory(empty / ".agent-test.sqlite3"), "practice-files")
        exercise_reply = "1. Two Sum: return two indices.\n2. Reverse Linked List: reverse a list."
        files = [
            {"path": "leetcode_questions/two_sum.py", "content": "def two_sum(nums, target):\n    pass\n"},
            {"path": "leetcode_questions/reverse_linked_list.py",
             "content": "def reverse_linked_list(head):\n    pass\n"},
        ]
        proposal = {"message": {"content": json.dumps({"files": files, "note": "Create practice skeletons."})}}
        with patch.object(chat, "count_prompt", return_value=30), \
             patch.object(chat, "run_research", return_value={"evidence": [], "notes": "", "warning": ""}), \
             patch.object(chat, "select_answer", return_value={"answer": exercise_reply}) as answer, \
             patch.object(chat, "complete", return_value=(proposal, {})) as complete:
            session.run("I want some 'leetcode' style questions that I can practice here in my IDE")
            self.assertIn("three programming exercises", answer.call_args.args[2])
            self.assertIn("recognizable, self-contained problems", answer.call_args.args[2])
            result = session.run(
                "Sorry, I meant create the skeletons of the files in this workspace (python please) "
                "and add the requirements at the top"
            )
        self.assertEqual(complete.call_args.kwargs["schema"], agent.NEW_FILES_SCHEMA)
        self.assertIn("Two Sum", str(complete.call_args.args[0]))
        self.assertIn("Applied 2 files", result["output"])
        for item in files:
            target = empty / item["path"]
            self.assertEqual(target.read_text(encoding="utf-8"), item["content"])

    def test_batch_write_failure_removes_created_files_and_directories(self):
        self.session.pending = agent.Edit(
            "batch-fail", "practice/first.py", b"", b"", "", "Create batch", new_file=True,
            batch_files=(("practice/first.py", b"first = True\n"),
                         ("practice/second.py", b"second = True\n")),
        )
        real_open = agent.os.open

        def fail_second(path, *args, **kwargs):
            if pathlib.Path(path).name == "second.py":
                raise OSError("simulated write failure")
            return real_open(path, *args, **kwargs)

        with patch.object(agent.os, "open", side_effect=fail_second):
            with self.assertRaisesRegex(OSError, "simulated write failure"):
                self.session.apply("batch-fail")
        self.assertFalse((self.root / "practice").exists())

    def test_new_c_files_warn_when_no_syntax_validator_is_installed(self):
        proposal = {"message": {"content": json.dumps({
            "files": [{"path": "practice.c", "content": "int solve(void);\n"}],
            "note": "Create a C practice skeleton.",
        })}}
        with patch.object(chat, "count_prompt", return_value=20), \
             patch.object(chat, "complete", return_value=(proposal, {})):
            preview = self.session.propose_new_files("Create a C practice skeleton")
        self.assertIn("Syntax checks unavailable", preview)
        self.assertFalse((self.root / "practice.c").exists())

    @unittest.skipUnless(shutil.which("git"), "Git is required for workspace creation")
    def test_small_intent_classifier_routes_ambiguous_file_request_using_history(self):
        empty = self.root / "intent-routing"
        empty.mkdir()
        subprocess.run(["git", "init", "-q", str(empty)], check=True)
        session = agent.Session(agent.Workspace(empty), None,
                                ChatMemory(empty / ".agent-test.sqlite3"), "intent-route")
        session.remember("I want LeetCode-style interview questions.", "Two Sum and Reverse Linked List exercises.")
        intent = {"message": {"content": json.dumps({
            "intent": "edit", "task": "Create separate Python skeleton files for the earlier exercises.",
            "question": "", "workspace_action": True, "workspace_lookup": "search", "language": "Python",
            "add_test": False,
        })}}
        files = {"message": {"content": json.dumps({
            "files": [
                {"path": "two_sum.py", "content": "def two_sum(nums, target):\n    pass\n"},
                {"path": "reverse_linked_list.py", "content": "def reverse_linked_list(head):\n    pass\n"},
            ],
            "note": "Create two exercise skeletons.",
        })}}
        request = "Could you turn those into separate Python files in this workspace?"
        with patch.object(agent.Session, "classify_intent", ORIGINAL_CLASSIFY_INTENT), \
             patch.object(chat, "count_prompt", return_value=30), \
             patch.object(chat, "complete", side_effect=[(intent, {}), (files, {})]) as complete:
            result = session.run(request)
        self.assertEqual(complete.call_count, 2)
        self.assertEqual(complete.call_args_list[0].kwargs["schema"], agent.INTENT_SCHEMA)
        self.assertIn("Two Sum", str(complete.call_args_list[0].args[0]))
        self.assertIn("Applied 2 files", result["output"])
        self.assertTrue(session.task_active)

    @unittest.skipUnless(shutil.which("git"), "Git is required for workspace creation")
    def test_practice_request_with_explicit_files_creates_skeletons_in_same_turn(self):
        empty = self.root / "practice-files"
        empty.mkdir()
        subprocess.run(["git", "init", "-q", str(empty)], check=True)
        session = agent.Session(agent.Workspace(empty), None,
                                ChatMemory(empty / ".agent-test.sqlite3"), "practice-files")
        request = (
            "I want LeetCode-style interview questions. Give me three medium exercises and skeletons "
            "of these programs as Python files, with requirements and input/output examples."
        )
        exercises = (
            "1. Subarray Sum Equals K: count contiguous subarrays summing to k. "
            "Example nums=[1,1,1], k=2 -> 2.\n"
            "2. Reverse Linked List: reverse nodes in place. Example 1->2->3 -> 3->2->1.\n"
            "3. Longest Substring: find the longest unique-character substring. "
            "Example 'abcabcbb' -> 3."
        )
        files = {"message": {"content": json.dumps({
            "files": [
                {"path": "subarray_sum_equals_k.py", "content": '"""Count subarrays summing to k. Example: [1, 1, 1], k=2 -> 2."""\n\ndef solve(nums, k):\n    # TODO\n    raise NotImplementedError\n'},
                {"path": "reverse_linked_list.py", "content": '"""Reverse a linked list. Example: 1->2->3 -> 3->2->1."""\n\nclass ListNode:\n    pass\n\ndef solve(head):\n    # TODO\n    raise NotImplementedError\n'},
                {"path": "longest_substring.py", "content": '"""Longest unique-character substring. Example: abcabcbb -> 3."""\n\ndef solve(text):\n    # TODO\n    raise NotImplementedError\n'},
            ], "note": "Created three exercise skeletons."})}}
        with patch.object(chat, "run_research", return_value={"evidence": [], "warning": ""}), \
             patch.object(chat, "select_answer", return_value={"answer": exercises}), \
             patch.object(chat, "count_prompt", return_value=30), \
             patch.object(chat, "complete", return_value=(files, {})) as complete:
            result = session.run(request)
        self.assertEqual(complete.call_args.kwargs["schema"], agent.NEW_FILES_SCHEMA)
        self.assertIn("Exercises to scaffold", str(complete.call_args.args[0]))
        self.assertIn("Applied 3 files", result["output"])
        self.assertEqual(len(list(empty.glob("*.py"))), 3)

    @unittest.skipUnless(shutil.which("git"), "Git is required for workspace creation")
    def test_file_followup_uses_history_and_applies_multiple_files(self):
        empty = self.root / "exercise-followup"
        empty.mkdir()
        subprocess.run(["git", "init", "-q", str(empty)], check=True)
        session = agent.Session(agent.Workspace(empty), None,
                                ChatMemory(empty / ".agent-test.sqlite3"), "exercise-followup")
        session.remember(
            "I want LeetCode interview exercises for Python.",
            "1. Subarray Sum Equals K ... 2. Reverse Linked List ... "
            "3. Longest Substring Without Repeating Characters ...",
        )
        request = (
            "Please provide the skeleton code, but do this by writing/creating the files and put it in there. "
            "Don't just give me the code in chat."
        )
        files = {"message": {"content": json.dumps({
            "files": [
                {"path": "subarray_sum.py", "content": "def solve(nums, k):\n    raise NotImplementedError\n"},
                {"path": "reverse_linked_list.py", "content": "def solve(head):\n    raise NotImplementedError\n"},
                {"path": "longest_substring.py", "content": "def solve(text):\n    raise NotImplementedError\n"},
            ], "note": "Created the requested practice files."})}}
        with patch.object(chat, "count_prompt", return_value=30), \
             patch.object(chat, "complete", return_value=(files, {})) as complete:
            result = session.run(request)
        self.assertEqual(complete.call_args.kwargs["schema"], agent.NEW_FILES_SCHEMA)
        self.assertIn("Applied 3 files", result["output"])
        self.assertEqual(len(list(empty.glob("*.py"))), 3)

    def test_batch_new_file_apply_checks_every_path_before_writing(self):
        conflict = self.root / "already_here.py"
        conflict.write_text("keep = True\n", encoding="utf-8")
        self.session.pending = agent.Edit(
            "batch-id", "first.py", b"", b"", "", "Create two files", new_file=True,
            batch_files=(("first.py", b"first = True\n"), ("already_here.py", b"replace = True\n")),
        )
        with self.assertRaisesRegex(ValueError, "path now exists"):
            self.session.apply("batch-id")
        self.assertFalse((self.root / "first.py").exists())
        self.assertEqual(conflict.read_text(encoding="utf-8"), "keep = True\n")

    def test_new_file_apply_does_not_overwrite_a_path_created_after_preview(self):
        target = self.root / "new_module.py"
        target.write_text("existing = True\n", encoding="utf-8")
        self.session.pending = agent.Edit("new-id", target.name, b"", b"new = True\n", "", "Create it", True)
        with self.assertRaisesRegex(ValueError, "path now exists"):
            self.session.apply("new-id")
        self.assertEqual(target.read_text(encoding="utf-8"), "existing = True\n")

    def test_coding_request_classifier_avoids_explanatory_questions(self):
        ask = {"message": {"content": json.dumps({
            "intent": "ask", "task": "", "question": "", "workspace_action": False,
            "workspace_lookup": "none", "language": "", "add_test": False,
        })}}
        edit = {"message": {"content": json.dumps({
            "intent": "edit", "task": "Add a Rust parser to the current project.", "question": "",
            "workspace_action": True, "workspace_lookup": "search", "language": "Rust", "add_test": False,
        })}}
        with patch.object(agent.Session, "classify_intent", ORIGINAL_CLASSIFY_INTENT), \
             patch.object(chat, "count_prompt", return_value=25), \
             patch.object(chat, "complete", side_effect=[(ask, {}), (edit, {})]) as complete:
            explanation = self.session.classify_intent(
                "Could you explain how to implement a sorting function?", context.Diagnostics(),
            )
            code_change = self.session.classify_intent(
                "Please make the Rust parser work with the checked-out project.", context.Diagnostics(),
            )
        self.assertEqual(explanation["intent"], "ask")
        self.assertFalse(explanation["workspace_action"])
        self.assertEqual(code_change["intent"], "edit")
        self.assertTrue(code_change["workspace_action"])
        self.assertEqual(code_change["language"], "Rust")
        self.assertEqual(complete.call_args_list[1].kwargs["schema"], agent.INTENT_SCHEMA)
        self.assertEqual(complete.call_args_list[0].kwargs["limit"], agent.INTENT_INITIAL_TOKENS)
        self.assertIn("conceptual questions about how an algorithm works", str(complete.call_args_list[0].args[0]))
        self.assertGreater(agent.INTENT_INITIAL_TOKENS, 80)

    def test_truncated_intent_classification_falls_back_safely(self):
        with patch.object(agent.Session, "classify_intent", ORIGINAL_CLASSIFY_INTENT), \
             patch.object(chat, "count_prompt", return_value=25), \
             patch.object(chat, "complete", return_value=(
                 {"finish_reason": "length", "message": {"content": '{"intent":"edit"'}}, {}
             )) as complete:
            result = self.session.classify_intent(
                "Please create a Python file.", context.Diagnostics(),
            )
        self.assertEqual(result["intent"], "clarify")
        self.assertFalse(result["workspace_action"])
        limits_used = [call.kwargs["limit"] for call in complete.call_args_list]
        self.assertEqual(complete.call_count, len(limits_used))
        self.assertGreater(complete.call_count, 2)
        self.assertEqual(limits_used[:4], [192, 384, 768, 1536])
        self.assertEqual(limits_used[-1], min(chat.CONTEXT_SIZE - 25 - 32, context.GENERATED))
        self.assertTrue(all(left < right for left, right in zip(limits_used, limits_used[1:])))

    def test_complete_intent_json_at_output_limit_is_still_usable(self):
        complete = {"message": {"content": json.dumps({
            "intent": "diagnose", "task": "Explain the failing calculation.", "question": "",
            "workspace_action": False, "workspace_lookup": "search", "language": "Python",
            "add_test": False,
        })}, "finish_reason": "length"}
        with patch.object(agent.Session, "classify_intent", ORIGINAL_CLASSIFY_INTENT), \
             patch.object(chat, "count_prompt", return_value=25), \
             patch.object(chat, "complete", return_value=(complete, {})):
            result = self.session.classify_intent(
                "Diagnose this Python error.", context.Diagnostics(),
            )
        self.assertEqual(result["intent"], "diagnose")
        self.assertEqual(result["workspace_lookup"], "search")

    def test_truncated_intent_is_retried_with_larger_budget_and_salvaged(self):
        valid = {"message": {"content": json.dumps({
            "intent": "diagnose", "task": "Explain the failing calculation.", "question": "",
            "workspace_action": False, "workspace_lookup": "search", "language": "Python",
            "add_test": False,
        })}, "finish_reason": "stop"}
        responses = [
            ({"finish_reason": "length", "message": {"content": '{"intent":"diagnose"'}}, {}),
            (valid, {}),
        ]
        with patch.object(agent.Session, "classify_intent", ORIGINAL_CLASSIFY_INTENT), \
             patch.object(chat, "count_prompt", return_value=25), \
             patch.object(chat, "complete", side_effect=responses) as complete:
            result = self.session.classify_intent(
                "Diagnose this Python error.", context.Diagnostics(),
            )
        self.assertEqual(result["intent"], "diagnose")
        self.assertEqual(complete.call_count, 2)
        self.assertEqual([call.kwargs["limit"] for call in complete.call_args_list], [192, 384])

    def test_identical_rejected_draft_stops_validation_retries(self):
        token = chat.DIAGNOSTICS.set(context.Diagnostics(call_limit=8, generated_limit=2048))
        try:
            def repeated(*_args):
                self.session.last_proposal = '{"path":"pricing.py","start":2,"end":2}'
                raise agent.ProposalError("The replacement does not change the file.")

            with patch.object(context, "EXTRA", 4), patch.object(self.session, "draft", side_effect=repeated) as draft:
                with self.assertRaisesRegex(agent.ProposalError, "Repeated identical proposal"):
                    self.session.propose("Fix the total.", self.hits, "test failed")
            self.assertEqual(draft.call_count, 2)
        finally:
            chat.DIAGNOSTICS.reset(token)

    def test_syntax_retry_reports_error_location_and_kind(self):
        def draft(new):
            return {"message": {"content": json.dumps({
                "path": "pricing.py", "start": 2, "end": 2,
                "new": new, "note": "Fix discount.",
            })}}, {}

        with patch.object(chat, "count_prompt", return_value=20), \
             patch.object(chat, "complete", side_effect=[
                 draft("    return price - discount\n  broken"),
                 draft("    return price - discount"),
             ]) as complete:
            self.session.propose("Fix the total.", self.hits, "")
        self.assertIn("syntax error at line", complete.call_args.args[0][0]["content"])
        self.assertIn("indentation", complete.call_args.args[0][0]["content"])
        retry_prompt = "\n".join(message["content"] for message in complete.call_args.args[0])
        self.assertIn("Rejected proposal", retry_prompt)
        self.assertIn("broken", retry_prompt)

    def test_adding_python_test_cannot_replace_existing_test(self):
        original = "def test_original():\n    assert True\n"
        extra = "def test_extra():\n    assert 2 + 2 == 4\n"
        hits = [({"name": "test_pricing.py", "line": 1, "text": original}, original.encode())]

        def draft(first, last, new):
            return {"message": {"content": json.dumps({
                "path": "test_pricing.py", "start": first, "end": last, "new": new, "note": "Test the total.",
            })}}, {}

        with patch.object(chat, "count_prompt", return_value=20), \
             patch.object(chat, "complete", side_effect=[draft(1, 2, extra), draft(2, 0, "\n" + extra)]) as complete:
            preview = self.session.propose("Add a regression test.", hits, "")
        self.assertIn("Preserve existing test functions", complete.call_args.args[0][0]["content"])
        self.assertEqual(complete.call_args.kwargs["schema"]["properties"]["start"]["enum"], [2])
        self.assertEqual(complete.call_args.kwargs["schema"]["properties"]["end"]["enum"], [0])
        self.assertIn("+def test_extra()", preview)
        self.assertNotIn("-def test_original()", preview)

    def test_adding_test_keeps_retrieved_implementation_evidence(self):
        tests = "import unittest\nfrom inventory import available\n\nclass InventoryTests(unittest.TestCase):\n    def test_existing(self):\n        self.assertTrue(available(3, 1))\n"
        implementation = "def available(stock, held):\n    return max(0, stock - held)\n"
        (self.root / "test_inventory.py").write_text(tests, encoding="utf-8")
        (self.root / "inventory.py").write_text(implementation, encoding="utf-8")
        noise = "def test_unrelated():\n    assert True\n"
        hits = [
            ({"name": "test_inventory.py", "line": 1, "text": tests}, tests.encode()),
            ({"name": "unrelated.py", "line": 1, "text": noise}, noise.encode()),
        ]
        reply = {"message": {"content": json.dumps({
            "path": "test_inventory.py", "start": 6, "end": 0,
            "new": "\n    def test_excess_holds(self):\n        self.assertEqual(available(2, 5), 0)",
            "note": "Check excess holds.",
        })}}
        with patch.object(chat, "count_prompt", return_value=20), \
             patch.object(chat, "complete", return_value=(reply, {})) as complete:
            self.session.propose("Add a regression test to test_inventory.py proving available returns zero when held exceeds stock.", hits, "")
        prompt = "\n".join(message["content"] for message in complete.call_args.args[0])
        self.assertIn("def available(stock, held)", prompt)
        self.assertIn("test_inventory.py", prompt)
        self.assertNotIn("unrelated.py", prompt)

    def test_additive_test_drops_an_exact_duplicate_of_an_existing_test(self):
        name = "test_inventory.py"
        source = (
            "import unittest\n\nclass InventoryTests(unittest.TestCase):\n"
            "    def test_available_normally(self):\n        self.assertEqual(available(10, 3), 7)\n"
        )
        proposal = (
            "    def test_available_normally(self):\n        self.assertEqual(available(10, 3), 7)\n"
            "    def test_excess_holds(self):\n        self.assertEqual(available(2, 5), 0)"
        )
        hit = ({"name": name, "line": 1, "text": source}, source.encode())
        reply = {"message": {"content": json.dumps({
            "path": name, "start": 5, "end": 0, "new": proposal, "note": "Test excess holds.",
        })}}
        with patch.object(chat, "count_prompt", return_value=20), \
             patch.object(chat, "complete", return_value=(reply, {})) as complete:
            preview = self.session.propose("Add a regression test to test_inventory.py.", [hit], "")
        self.assertEqual(complete.call_count, 1)
        self.assertNotIn("+    def test_available_normally", preview)
        self.assertIn("+    def test_excess_holds", preview)

    def test_complete_python_function_is_aligned_to_its_shown_definition(self):
        revised = self.original.decode().replace("\r\n", "\n").replace("price + discount", "price - discount")
        reply = {"message": {"content": json.dumps({
            "path": "pricing.py", "start": 2, "end": 2, "new": revised, "note": "Fix discount.",
        })}}
        with patch.object(chat, "count_prompt", return_value=20), \
             patch.object(chat, "complete", return_value=(reply, {})) as complete:
            self.session.propose("Fix pricing.py.", self.hits, "")
        self.assertEqual(complete.call_count, 1)
        self.assertEqual(self.session.pending.updated, self.original.replace(b"+", b"-"))

    def test_failed_new_test_can_be_repaired_without_rewriting_original_tests(self):
        name = "test_pricing.py"
        initial = "def test_original():\n    assert True\n"
        current = initial + "\ndef test_extra():\n    assert False\n"
        hits = [({"name": name, "line": 1, "text": current}, current.encode())]
        self.session.last_edit = agent.Edit("old", name, initial.encode(), current.encode(), "", "Add a test.")
        reply = {"message": {"content": json.dumps({
            "path": name, "start": 5, "end": 5, "new": "    assert 2 + 2 == 4", "note": "Repair the test.",
        })}}
        with patch.object(chat, "count_prompt", return_value=20), \
             patch.object(chat, "complete", return_value=(reply, {})) as complete:
            self.session.propose("Add a test.", hits, "The new test failed.")
        self.assertIn(5, complete.call_args.kwargs["schema"]["properties"]["end"]["enum"])
        self.assertTrue(self.session.pending.updated.decode().startswith(initial))
        self.assertIn("assert 2 + 2 == 4", self.session.pending.updated.decode())

    def test_edit_of_named_file_uses_only_that_file(self):
        other = ({"name": "other.py", "line": 1, "text": "pass\n"}, b"pass\n")
        draft = {"message": {"content": json.dumps({
            "path": "pricing.py", "start": 2, "end": 2,
            "new": "    return price - discount", "note": "Fix discount.",
        })}}
        with patch.object(chat, "count_prompt", return_value=20), \
             patch.object(chat, "complete", return_value=(draft, {})) as complete:
            self.session.propose("Fix pricing.py.", [other, *self.hits], "")
        messages = complete.call_args.args[0]
        self.assertNotIn("other.py", str(messages))
        self.assertIn("2 |     return price + discount", str(messages))

    @unittest.skipUnless(shutil.which("git"), "Git is required for workspace search")
    def test_definition_search_gets_past_many_references(self):
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        references = self.root / "a_references"
        references.mkdir()
        for index in range(610):
            (references / f"example{index}.py").write_text("unquote_plus('a+b')\n", encoding="utf-8")
        (self.root / "z_definition.py").write_text(
            "# Heading\nclass Decoder:\n    def unquote_plus(value):\n        return value.replace('+', ' ')\n",
            encoding="utf-8",
        )
        hits = self.session.workspace.search("Where is unquote_plus defined?", source_only=True)
        self.assertEqual(hits[0][0]["name"], "z_definition.py")
        evidence = agent.numbered(hits[0][0])["text"]
        self.assertIn("3 |     def unquote_plus", evidence)
        self.assertIn("Python definition: Decoder.unquote_plus at line 3", evidence)

    @unittest.skipUnless(shutil.which("git"), "Git is required for workspace search")
    def test_base_lookup_omits_matching_override_when_base_is_visible(self):
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        (self.root / "callback.py").write_text(
            "class Parser:\n    def handle_starttag(self): pass\n", encoding="utf-8",
        )
        (self.root / "derived.py").write_text(
            "from callback import Parser\nclass Custom(Parser):\n    def handle_starttag(self): pass\n",
            encoding="utf-8",
        )
        workspace = self.session.workspace
        ordinary = workspace.search("Find handle_starttag", source_only=True)
        base = workspace.search("Find the base handle_starttag definition", source_only=True)
        self.assertIn("Custom.handle_starttag", [item.get("definition") for item, _ in ordinary])
        self.assertEqual([item.get("definition") for item, _ in base], ["Parser.handle_starttag"])

    def test_plain_repository_question_routes_to_source_and_remembers_answer(self):
        with patch.object(self.session.workspace, "search", return_value=self.hits) as search, \
             patch.object(chat, "select_answer", return_value={"answer": "In pricing.py:1."}) as answer:
            prompt = "Find discount_price in this codebase"
            self.assertIn("In pricing.py:1.", self.session.run(prompt)["output"])
            search.assert_called_once_with(prompt, source_only=True)
            self.assertEqual(answer.call_args.args[0]["files"], [agent.numbered(self.hits[0][0])])
            self.session.run("What file did we just find?")
            self.assertIn("In pricing.py:1.", answer.call_args.args[5][0])

    def test_exact_definition_starts_small_and_can_fall_back(self):
        exact = {**self.hits[0][0], "definition": "discount_price", "definition_line": 1}
        other = {"name": "calls.py", "line": 1, "text": "from pricing import discount_price"}
        hits = [(exact, self.original), (other, other["text"].encode())]
        prompt = "Where is discount_price defined in this codebase?"
        self.assertIsNone(agent.focused_source(prompt + " Include callers.", [exact, other]))
        self.assertIsNone(agent.focused_source(prompt, [exact, {**exact, "name": "second.py"}]))
        with patch.object(self.session.workspace, "search", return_value=hits), \
             patch.object(chat, "select_answer", side_effect=[
                 {"answer": "An answer without a citation."}, {"answer": "See pricing.py:1."},
                 {"answer": "discount_price is defined in pricing.py:1."},
             ]) as answer:
            self.assertIn("pricing.py:1", self.session.run(prompt)["output"])
        first, second, retry = [call.args[0]["files"] for call in answer.call_args_list]
        self.assertEqual(len(first), 1)
        self.assertIs(first[0]["focused"], chat.FOCUSED_FILE)
        self.assertEqual(len(second), 2)
        self.assertEqual(len(retry), 1)

    def test_source_answer_validator_accepts_natural_path_line_citation(self):
        source = {
            "name": "src/auth.py", "line": 1,
            "text": "def login_handler(username, password):\n    return {\"status\": \"ok\"}\n",
            "definition": "login_handler", "definition_line": 1,
        }
        answer = (
            "login_handler is defined in src/auth.py at line 1. "
            "Missing credentials return invalid; valid credentials return ok with the user."
        )
        self.assertEqual(agent.source_citations(answer, [source]), [(source, 1)])
        self.assertTrue(agent.source_answer_supported(answer, "Where is login_handler defined?", [source]))

    def test_edit_prompt_adds_test_and_repair_instructions_only_when_needed(self):
        self.assertNotIn("Add a test by setting", agent.edit_instructions(False, False, ""))
        self.assertIn("exact ending line as the insertion anchor", agent.edit_instructions(True, True, ""))
        self.assertIn("Repair the newly added test", agent.edit_instructions(True, False, ""))
        self.assertIn("Use a valid range", agent.edit_instructions(False, False, "Use a valid range"))

    def test_saved_history_can_resume_and_recall_an_older_turn(self):
        self.session.remember("Remember account-handler tag BLUEBIRD.", "Recorded BLUEBIRD.")
        for index in range(5):
            self.session.remember(f"Colour discussion {index}", "Green.")
        resumed = agent.Session(agent.Workspace(self.root), None, self.memory, "test")
        recent, recalled = resumed.history("What was the account-handler tag?")
        self.assertNotIn("BLUEBIRD", "\n".join(recent))
        self.assertIn("BLUEBIRD", "\n".join(recalled))
        separate = agent.Session(agent.Workspace(self.root), None, self.memory, "another")
        self.assertEqual(separate.history("account-handler"), ([], []))

    @unittest.skipUnless(shutil.which("git"), "Git is required for workspace search")
    def test_repository_overview_supplies_readme_and_file_listing(self):
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        (self.root / "README.md").write_text("# Pricing tools\nCalculates discounts.", encoding="utf-8")
        (self.root / ".env").write_text("Hidden.", encoding="utf-8")
        with patch.object(chat, "select_answer", return_value={"answer": "This project calculates discounts."}) as answer:
            response = self.session.run("could you tell me about this codebase", web=True)
            self.assertIn("This project calculates discounts.", response["output"])
            files = answer.call_args.args[0]["files"]
            self.assertIn("pricing.py", files[0]["text"])
            self.assertNotIn(".env", files[0]["text"])
            self.assertIn("Calculates discounts.", files[1]["text"])
            self.assertEqual(answer.call_args.args[3]["queries"], [])


class RuntimeTests(unittest.TestCase):
    def test_inference_benchmark_uses_reproducible_quality_fixtures(self):
        self.assertEqual(set(benchmark_inference.VARIANTS), {"baseline", "ngram-mod", "ngram-simple"})
        for case in benchmark_inference.CASES:
            self.assertTrue(benchmark_inference.quality_check(case, (
                ("```python\ndef sort_values(values):\n    return sorted(values)\n```"
                 if case["id"] == "python_sort" else
                 "```python\ndef count_words(text):\n    return len(text.split())\n```")
                if "function" in case else (
                    "A prefix sum map counts previous sums, including negative values, for the target."
                    if case["id"] == "prefix_sum_explanation"
                    else "Logger::flush is declared but not defined; check its implementation in the source file is compiled."
                )
            )))
        self.assertFalse(benchmark_inference.quality_check(
            benchmark_inference.CASES[0], "```python\ndef sort_values(values):\n    return []\n```"))

    def test_inference_benchmark_reads_streamed_runner_timings(self):
        import io

        events = [
            {"choices": [{"delta": {"content": "Short answer."}}]},
            {"usage": {"prompt_tokens": 40, "completion_tokens": 3},
             "timings": {"prompt_n": 30, "prompt_ms": 150, "prompt_per_second": 200.0,
                         "cache_n": 10, "predicted_n": 3, "predicted_ms": 300,
                         "predicted_per_second": 10.0}},
        ]
        stream = b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)
        stream += b"data: [DONE]\n\n"
        with patch.object(benchmark_inference, "urlopen", return_value=io.BytesIO(stream)):
            result = benchmark_inference.request_stream("http://runner/chat", "test", "question", 32)
        self.assertEqual(result["input_tokens"], 40)
        self.assertEqual(result["output_tokens"], 3)
        self.assertEqual(result["output_characters"], len("Short answer."))
        self.assertEqual(result["prompt_eval_tokens_per_second"], 200.0)
        self.assertEqual(result["cached_input_tokens"], 10)
        self.assertEqual(result["generation_tokens_per_second"], 10.0)

    def test_task_spec_benchmark_has_balanced_fields_and_equivalent_envelopes(self):
        self.assertGreaterEqual(len(benchmark_task_spec.CASES), 20)
        for case in benchmark_task_spec.CASES:
            self.assertEqual(set(case["expected"]), set(benchmark_task_spec.FIELDS))
            text_request = json.loads(benchmark_task_spec.build_input(case, "json"))
            self.assertEqual(text_request["user_request"], case["request"])
            self.assertEqual(text_request["recent_conversation"], case["history"] or "(none)")
            self.assertIn("User request:", benchmark_task_spec.build_input(case, "text"))

    def test_task_spec_classifier_scores_each_field_independently(self):
        case = benchmark_task_spec.CASES[0]
        prediction = {key: value for key, value in case["expected"].items()}
        prediction["response_length"] = "short"
        response = {"choices": [{"message": {"content": json.dumps(prediction)},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 12}}
        with patch.object(benchmark_task_spec, "request_json", return_value=response):
            result = benchmark_task_spec.classify("http://127.0.0.1:18081", "test", case, "json")
        self.assertTrue(result["valid_schema"])
        self.assertFalse(result["exact_correct"])
        self.assertFalse(result["field_correct"]["response_length"])
        self.assertTrue(result["field_correct"]["intent"])

    def test_intent_benchmark_has_examples_for_all_routes_and_no_write_questions(self):
        routes = {case["route"] for case in benchmark_intent.CASES}
        self.assertEqual(routes, set(benchmark_intent.ROUTES) | {"practice_files"})
        discussion = next(case for case in benchmark_intent.CASES if case["id"] == "ask_file_discussion")
        self.assertEqual(discussion["route"], "ask")
        self.assertFalse(discussion.get("workspace_action", False))
        followup = next(case for case in benchmark_intent.CASES if case["id"] == "edit_file_followup")
        self.assertTrue(followup["history"])

    def test_intent_benchmark_parses_classifier_schema(self):
        response = {"choices": [{"message": {"content": json.dumps({
            "intent": "edit", "task": "Create a Rust source file.", "question": "",
            "workspace_action": True, "workspace_lookup": "search", "language": "Rust", "add_test": False,
        })}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 12, "completion_tokens": 5}}
        with patch.object(benchmark_intent, "request_json", return_value=response):
            result = benchmark_intent.classify("http://127.0.0.1:18081", "intent-router", {
                "prompt": "Write this to a project file.",
            })
        self.assertEqual(result["route"], "edit")
        self.assertTrue(result["workspace_action"])
        self.assertEqual(result["generated_tokens"], 5)

    def test_native_platform_defaults_and_linux_acceleration_override(self):
        import os

        profiles = [
            ("win32", "AMD64", "28", "Vulkan0", "q8_0", "on"),
            ("darwin", "arm64", "auto", None, "f16", "auto"),
            ("darwin", "x86_64", "0", None, "f16", "auto"),
            ("linux", "aarch64", "0", None, "f16", "auto"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            (root / "Qwen3-4B-Q4_K_M.gguf").touch()
            coder = root / "qwen2.5-coder-3b-instruct-q4_k_m.gguf"
            coder.touch()
            with patch.dict(os.environ, {}, clear=True), patch.object(runtime, "runner_location", return_value="runner"):
                for system, architecture, layers, device, kv, flash in profiles:
                    with self.subTest(platform=system, architecture=architecture), \
                         patch.object(runtime.sys, "platform", system), \
                         patch.object(runtime.platform, "machine", return_value=architecture):
                        args = runtime.runner_arguments(root, alias="test", port=8080, context=8192, thinking=640)
                        self.assertEqual(args[args.index("--gpu-layers") + 1], layers)
                        self.assertEqual(args[args.index("--cache-type-v") + 1], kv)
                        self.assertEqual(args[args.index("--flash-attn") + 1], flash)
                        self.assertEqual(args[args.index("--host") + 1], "127.0.0.1")
                        if device:
                            self.assertEqual(args[args.index("--device") + 1], device)
                        else:
                            self.assertNotIn("--device", args)
                with patch.object(runtime.sys, "platform", "linux"), \
                     patch.dict(os.environ, {"LOCAL_AI_GPU_LAYERS": "auto", "LOCAL_AI_DEVICE": "Vulkan0"}):
                    args = runtime.runner_arguments(root, alias="test", port=8080, context=4096,
                                                    thinking=640, cache_prompt=False)
                    self.assertIn("--device", args)
                    self.assertEqual(args[args.index("--gpu-layers") + 1], "auto")
                    self.assertIn("--no-cache-prompt", args)
                with patch.object(runtime.sys, "platform", "win32"), \
                     patch.object(runtime.platform, "machine", return_value="AMD64"):
                    args = runtime.runner_arguments(root, alias="test", port=8080, context=4096,
                                                    thinking=640, model=coder)
                    self.assertEqual(args[args.index("--model") + 1], str(coder.absolute()))

    def test_process_options_are_native(self):
        with patch("llama_runtime.os.name", "posix"):
            self.assertEqual(runtime.process_options(), {"start_new_session": True})
        with patch("llama_runtime.os.name", "nt"), \
             patch.object(runtime.subprocess, "CREATE_NEW_PROCESS_GROUP", 512, create=True):
            self.assertEqual(runtime.process_options(), {"creationflags": 512})

    def test_file_path_rules_cover_both_families(self):
        self.assertTrue(is_local_absolute(r"C:\project\main.py", windows=True))
        self.assertFalse(is_local_absolute(r"\\server\share\main.py", windows=True))
        self.assertTrue(is_local_absolute("/home/example/main.py", windows=False))
        self.assertFalse(is_local_absolute("project/main.py", windows=False))
        self.assertFalse(is_local_absolute("//server/main.py", windows=False))

class ContextTests(unittest.TestCase):
    def test_attachment_is_part_of_current_user_message(self):
        def count(messages, options):
            return sum(len(message["content"].split()) for message in messages)

        messages, _, _, _ = context.build_context(
            count, "System", "Summarise the file", [
                ("Local file", "paper.txt\nActual evidence", True),
                ("Recent turn", "I cannot see an attachment.", False),
            ], False, 100, current_labels=("Local file",),
        )
        self.assertEqual(messages[-1]["role"], "user")
        self.assertIn("Actual evidence", messages[-1]["content"])
        self.assertTrue(messages[-1]["content"].endswith("Summarise the file"))
        self.assertNotIn("cannot see", messages[-1]["content"])

    def test_priority_and_template_budget(self):
        def count(messages, options):
            return 7 + sum(len(entry["content"].split()) for entry in messages)

        sections = [("memory", "port 9467", False), ("tool", "stale " * 220, False),
                    ("duplicate", "port 9467", False), ("recent", "another detail", False)]
        with patch.object(context, "CONTEXT", 130):
            messages, used, dropped, kept = context.build_context(
                count, "system", "current prompt", sections, True, 40,
            )
            self.assertEqual(messages[-1]["content"], "current prompt")
            self.assertLessEqual(used + 40 + 32, 130)
            self.assertEqual(dropped, 1)
            self.assertEqual([key for key, _ in kept], ["memory", "recent"])
            with self.assertRaises(context.BudgetError):
                context.build_context(count, "system", "keep " * 80, [], False, 40)

    def test_adaptive_modes_and_inference_limits(self):
        self.assertEqual(context.route("What is 7 * 8?", "auto"), (False, False))
        self.assertEqual(context.route("Debug this race condition", "auto"), (True, False))
        self.assertEqual(context.route("Why should I choose it?", "auto"), (False, True))
        self.assertEqual(context.route("Debug this", "quick"), (False, False))
        with patch.object(context, "CALLS", 2), patch.object(context, "GENERATED", 100):
            info = context.Diagnostics()
            with self.assertRaises(context.BudgetError):
                info.start(90, reserve=20)
            info.start(40)
            info.finish(40, 15, 10)
            info.start(90)
            with self.assertRaises(context.BudgetError):
                info.start(1)

    def test_diagnostics_aggregate_runner_throughput_and_cache_metrics(self):
        info = context.Diagnostics()
        info.start(50)
        info.finish(50, 60, 20, {
            "prompt_n": 40, "prompt_ms": 200, "cache_n": 20,
            "predicted_n": 20, "predicted_ms": 100,
        })
        info.start(50)
        info.finish(50, 40, 10, {
            "prompt_n": 35, "prompt_ms": 350, "cache_n": 5,
            "predicted_n": 10, "predicted_ms": 200,
        })
        report = info.report("test")
        self.assertEqual(report["cached_input_tokens"], 25)
        self.assertEqual(report["cache_reuse_percent"], 25.0)
        self.assertEqual(report["prompt_eval_ms"], 550.0)
        self.assertEqual(report["prompt_eval_tokens_per_second"], 136.4)
        self.assertEqual(report["generation_eval_ms"], 300.0)
        self.assertEqual(report["generation_tokens_per_second"], 100.0)
        self.assertEqual(report["mean_generated_tokens_per_call"], 15.0)

    def test_complete_returns_and_aggregates_llama_timings(self):
        diagnostic = context.Diagnostics()
        token = chat.DIAGNOSTICS.set(diagnostic)
        response = {
            "choices": [{"message": {"content": "Concise answer."}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 60, "completion_tokens": 20},
            "timings": {"prompt_n": 40, "prompt_ms": 200, "prompt_per_second": 200.0,
                        "cache_n": 20, "predicted_n": 20, "predicted_ms": 100,
                        "predicted_per_second": 200.0},
        }
        try:
            with patch.object(chat, "count_prompt", return_value=60), \
                 patch.object(chat, "backend", return_value=response):
                _, metrics = chat.complete([{"role": "user", "content": "question"}],
                                           thinking=False, limit=40)
            report = diagnostic.report("test")
        finally:
            chat.DIAGNOSTICS.reset(token)
        self.assertEqual(metrics["prompt_eval_tokens_per_second"], 200.0)
        self.assertEqual(metrics["cached_tokens"], 20)
        self.assertEqual(metrics["generation_eval_ms"], 100)
        self.assertEqual(report["cache_reuse_percent"], 33.3)
        self.assertEqual(report["generation_tokens_per_second"], 200.0)

    def test_diagnostics_do_not_invent_missing_runner_timings(self):
        info = context.Diagnostics()
        info.start(40)
        info.finish(40, 15, 10)
        report = info.report("test")
        self.assertIsNone(report["prompt_eval_tokens_per_second"])
        self.assertIsNone(report["generation_tokens_per_second"])
        self.assertIsNone(report["cache_reuse_percent"])
        self.assertEqual(report["mean_generated_tokens_per_call"], 10.0)

    def test_review_expands_only_when_required(self):
        from types import SimpleNamespace
        from uuid import uuid4

        def count(messages, options):
            return 7 + sum(len(entry["content"].split()) for entry in messages)

        conversation, turn = str(uuid4()), str(uuid4())
        memory = SimpleNamespace(
            review_target=lambda selected, _: (2, "Original question", "draft " * 80) if selected == conversation else None,
            source=lambda *_: [], recall=lambda *_, **__: [], save_review=lambda *_: None,
        )
        response = ({"message": {"content": "Useful review."}}, {"prompt_tokens": 120})
        token = chat.DIAGNOSTICS.set(context.Diagnostics())
        try:
            with patch.object(chat, "MEMORY", memory), patch.object(chat, "count_prompt", count), \
                 patch.object(chat, "complete", return_value=response) as infer, \
                 patch.object(chat, "backend", return_value={"tokens": [1, 2, 3]}), \
                 patch.object(context, "REVIEW_TOKENS", 64), patch.object(context, "REVIEW_WINDOW", 160), \
                 patch.object(context, "CONTEXT", 512), patch.object(chat, "CONTEXT_SIZE", 512):
                result = chat.review_answer({"conversation": conversation, "turn": turn})
                self.assertEqual(result["working_context"], 512)
                infer.assert_called_once()
                with self.assertRaises(ValueError):
                    chat.review_answer({"conversation": str(uuid4()), "turn": turn})
                infer.reset_mock()
                infer.side_effect = [
                    ({"message": {"content": "Cut off draft"}, "finish_reason": "length"}, {}),
                    response,
                ]
                result = chat.review_answer({"conversation": conversation, "turn": turn})
                self.assertEqual(result["text"], "Useful review.")
                self.assertEqual(result["diagnostics"]["review_budget_retries"], 1)
                self.assertEqual(infer.call_count, 2)
        finally:
            chat.DIAGNOSTICS.reset(token)


class MemoryTests(unittest.TestCase):
    def test_persistence_retrieval_and_exact_source(self):
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "memory.sqlite3"
            memory = ChatMemory(path)
            state = {"objective": "Migrate Glacier", "constraints": "port 9467"}
            source = {"title": "Docs", "url": "https://example.org", "snippet": "Use port 9467."}
            memory.remember("a", "first", "Remember Glacier uses port 9467.", "Acknowledged.", "", [source], state)
            for index in range(5):
                memory.remember("a", str(index), "New wallpaper", "Blue", "")
            memory.remember("b", "first", "Glacier uses port 1111.", "Acknowledged.", "")
            restored = ChatMemory(path)
            self.assertEqual(restored.state("a"), state)
            self.assertIn("9467", restored.recall("a", "Glacier port")[0])
            self.assertNotIn("1111", " ".join(restored.recall("a", "Glacier port")))
            self.assertEqual(restored.source("a", 1), [source])
            self.assertEqual(restored.source("b", 1), [])
            self.assertEqual(restored.remember("a", "first", "bad retry", "", "")[1], 6)
            self.assertEqual(restored.conversations()[-1], {
                "id": "a", "title": "Remember Glacier uses port 9467.",
            })
            transcript = restored.transcript("a")
            self.assertEqual(transcript["archivedTurns"], 6)
            self.assertEqual(transcript["turns"][0]["sources"], [source])
            self.assertEqual(transcript["taskState"], state)
            self.assertEqual(restored.transcript("unknown")["turns"], [])
            rowid, _, _ = restored.review_target("a", "first")
            restored.save_review(rowid, {"text": "Review of the first reply."})
            self.assertEqual(ChatMemory(path).transcript("a")["turns"][0]["review"]["text"],
                             "Review of the first reply.")
            self.assertIsNone(restored.transcript("b")["turns"][0]["review"])


class ToolTests(unittest.TestCase):
    def test_local_file_path_and_excerpt_validation(self):
        for invalid in (r"\\server\share\code.py", r"C:\NUL", r"C:\note.txt:stream", "relative.py"):
            with self.subTest(path=invalid), self.assertRaises(ValueError):
                read_shared_file(invalid)
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "sample.py"
            path.write_text("print(42)", encoding="utf-8")
            self.assertEqual(read_shared_file(str(path)), {"name": "sample.py", "text": "print(42)"})
        valid = [{"name": "sample.py", "line": 1, "text": "print(42)"}]
        self.assertEqual(validate_excerpts(valid), valid)
        with self.assertRaises(ValueError):
            validate_excerpts([{**valid[0], "line": 0}])

    def test_local_file_request_is_only_a_proposal(self):
        with patch.object(chat, "complete", return_value=(
            {"message": {"content": '{"query":"login","reason":"I need the handler location."}'}}, {},
        )) as complete:
            self.assertIsNone(chat.plan_file_search("Say hello"))
            complete.assert_not_called()
            result = chat.plan_file_search("Find the login handler in the repository")
            self.assertEqual(result, {"query": "login", "reason": "I need the handler location."})
            complete.assert_called_once()

    def test_explicit_local_repository_offer_needs_no_inference(self):
        prompt = "Find authenticate_user in this codebase"
        with patch.object(chat, "complete") as complete:
            result = chat.plan_file_search(prompt)
        self.assertIn("authenticate_user", result["query"])
        complete.assert_not_called()

    def test_search_discards_malformed_sources(self):
        response = io.BytesIO(
            b'{"results":[null,{"url":"javascript:alert(1)","content":"bad"},'
            b'{"url":"https://example.org","title":"Docs","content":"Useful evidence."}]}'
        )
        with patch.object(chat, "urlopen", return_value=response):
            self.assertEqual(chat.search_web("example")[0]["title"], "Docs")

    def test_web_search_ranks_known_source_classes_stably(self):
        results = [
            {"url": "https://example.org/blog", "title": "General", "content": "General overview."},
            {"url": "https://arxiv.org/abs/1234", "title": "Preprint", "content": "Research abstract."},
            {"url": "https://aclanthology.org/2026.test", "title": "Proceedings", "content": "Published paper."},
            {"url": "https://learn.microsoft.com/cpp", "title": "Documentation", "content": "Official reference."},
        ]
        response = io.BytesIO(json.dumps({"results": results}).encode())
        with patch.object(chat, "urlopen", return_value=response):
            self.assertEqual(
                [item["title"] for item in chat.search_web("C++ reference")],
                ["Documentation", "Proceedings", "Preprint"],
            )

    def test_repeat_query_stops_research(self):
        with patch.object(chat, "plan_search", side_effect=[
            ("same query", ""), ("Same Query!", "notes [1]"), ("same query", "notes [1]"),
        ]), \
             patch.object(chat, "search_web", return_value=[
                 {"url": "https://example.org", "title": "Docs", "snippet": "No additional data."}
             ]) as search:
            result = chat.run_research("", "prompt", None, True, lambda event: None)
            search.assert_called_once()
            self.assertEqual(result["notes"], "notes [1]")
            self.assertIn("repeated", result["warning"])

    def test_duplicate_can_narrow_an_explicit_evidence_gap(self):
        result = chat.narrow_query("latest Acme Widget API version and its license", "Find the version and license", [
            {"id": 1, "title": "Docs", "snippet": "The license is not specified on this page."},
        ])
        self.assertEqual(result, "Acme Widget API license")

    def test_evidence_without_url_remains_usable_for_query_narrowing(self):
        evidence = [{"id": 1, "title": "Docs", "snippet": "The license is not specified on this page."}]
        text = chat.evidence_text(evidence)
        self.assertIn("Docs", text)
        self.assertIn("quality not classified", text)

    def test_invalid_state_and_arithmetic_verification(self):
        diagnostic = context.Diagnostics()
        token = chat.DIAGNOSTICS.set(diagnostic)
        try:
            with patch.object(chat, "count_prompt", return_value=10), \
                 patch.object(chat, "complete", return_value=({"message": {"content": '{"objective": 123}'}}, {})):
                self.assertEqual(chat.update_task({"objective": "old"}, "new", "reply", []), {"objective": "old"})
            self.assertEqual(chat.verify_arithmetic("What is 14 * 6?", "85", diagnostic), "84")
            self.assertIsNotNone(chat.python_syntax_error("Generate Python", "```python\nx =\n```"))
            self.assertIsNone(chat.python_syntax_error("Generate Python", "```python\nx = 1\n```"))
            self.assertEqual(diagnostic.events["verification_failures"], 2)
        finally:
            chat.DIAGNOSTICS.reset(token)

    def test_model_can_escalate_once(self):
        diagnostic = context.Diagnostics()
        token = chat.DIAGNOSTICS.set(diagnostic)
        try:
            with patch.object(chat, "answer", side_effect=[
                {"answer": "THINK", "limited": False},
                {"answer": "A reasoned reply.", "limited": False},
            ]) as answer, patch.object(chat, "backend", return_value={"tokens": [1, 2, 3]}):
                result = chat.select_answer(
                    {"mode": "auto"}, "", "Why should I compare these approaches?",
                    {"evidence": []}, [], [], {}, None, None,
                )
            self.assertEqual(result["answer"], "A reasoned reply.")
            self.assertEqual(diagnostic.events["escalations"], 1)
            self.assertTrue(answer.call_args.args[2])
        finally:
            chat.DIAGNOSTICS.reset(token)

    def test_final_reply_is_buffered_and_shortened_if_over_budget(self):
        diagnostic = context.Diagnostics()
        token = chat.DIAGNOSTICS.set(diagnostic)
        events = []

        def draft(*args, **kwargs):
            if kwargs.get("concise"):
                return {"answer": "Short answer.", "limited": False}
            args[7]({"reasoning_content": "Think first."})
            args[7]({"content": "Unapproved draft."})
            return {"answer": "Unapproved draft.", "limited": False}

        try:
            with patch.object(chat, "answer", side_effect=draft) as infer, \
                 patch.object(chat, "backend", side_effect=[
                     {"tokens": range(context.REPLY + 1)}, {"tokens": [1, 2]},
                 ]):
                result = chat.select_answer(
                    {"mode": "think"}, "", "Explain the topic", {"evidence": []},
                    [], [], {}, None, events.append,
                )
            self.assertEqual(result["answer"], "Short answer.")
            self.assertEqual(infer.call_count, 2)
            self.assertEqual(events[0], {"reasoning_content": "Think first."})
            self.assertTrue(all("content" not in event for event in events))
            self.assertEqual(diagnostic.events["reply_budget_retries"], 1)
        finally:
            chat.DIAGNOSTICS.reset(token)


if __name__ == "__main__":
    unittest.main()
