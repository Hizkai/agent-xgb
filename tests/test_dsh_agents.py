from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentxgb import dsh_agents  # noqa: E402


def namer_payload() -> dict:
    return {
        "schema_version": "agentxgb.namer.input.v1",
        "task_id": "T-smoke",
        "hosts": ["example-shop.com", "marketplace.test"],
        "evidence": [
            {
                "host": "example-shop.com",
                "g": 0.42,
                "h": 0.11,
                "n": 1200,
                "enrichment": 3.5,
            }
        ],
        "secret_marker": "DO-NOT-LOG-THIS-PROMPT",
    }


def proposer_output() -> dict:
    return {
        "schema_version": "agentxgb.proposer.v1",
        "task_id": "T-1",
        "proposals": [
            {
                "local_id": "P-1",
                "op": "add",
                "node": None,
                "axis": "topic",
                "name": "高端包袋",
                "definition": "访问高端箱包品牌自营站的用户",
                "matchers": [
                    {
                        "type": "host_dict",
                        "expr": ["louisvuitton.com", "hermes.com"],
                        "matcher_v": 1,
                    }
                ],
                "matcher_combine": "any",
                "features": [{"template": "count", "window": "30d"}],
                "why_not_xgb": "host 词袋无法跨等价 host 泛化",
                "counter_examples": [
                    {"host": "tmall.com", "reason": "综合电商不能整体归入"}
                ],
                "anchors": {
                    "pos": ["louisvuitton.com"],
                    "neg": ["tmall.com"],
                    "boundary": [],
                },
                "expected_mechanism": "高消费意图",
                "evidence_refs": ["E-1"],
                "cost": {"llm_calls": 0, "retrain": 1},
                "confidence": 0.82,
            }
        ],
        "abstentions": [],
    }


def namer_output() -> dict:
    return {
        "schema_version": "agentxgb.namer.v1",
        "status": "ok",
        "name": "高端包袋",
        "definition": "访问高端箱包品牌自营站的用户",
        "axis": "topic",
        "matcher": {
            "matchers": [
                {
                    "type": "host_dict",
                    "expr": ["example-shop.com"],
                    "matcher_v": 1,
                }
            ],
            "matcher_combine": "any",
        },
        "positive_examples": ["example-shop.com"],
        "counter_examples": [
            {"host": "marketplace.test", "reason": "综合市场不整体归入"}
        ],
        "boundary_examples": [],
        "mechanism": "高消费意图",
        "confidence": 0.86,
        "reason": None,
    }


def reviewer_payload() -> dict:
    return {
        "schema_version": "agentxgb.reviewer.input.v1",
        "label_id": "L-1",
        "definition": "访问高端品牌自营站的用户",
        "samples": [
            {
                "sample_id": "S-1",
                "host": "example-shop.com",
                "path": "/bags/123",
                "evidence": {"visited_brand_store": True},
            }
        ],
    }


def reviewer_output() -> dict:
    return {
        "schema_version": "agentxgb.reviewer.v1",
        "label_id": "L-1",
        "verdicts": [
            {
                "sample_id": "S-1",
                "verdict": "match",
                "confidence": 0.92,
                "reason": "样本来自品牌自营站",
            }
        ],
        "notes": "",
    }


def completed_process(
    *,
    final_text: str,
    returncode: int = 0,
    stderr: str = "",
    session_id: str = "session-test",
    reason: dict | None = None,
    extra_events: list[dict] | None = None,
) -> subprocess.CompletedProcess[str]:
    events: list[dict] = [
        {"type": "session", "sessionId": session_id, "cwd": "/tmp/work"},
        *(extra_events or []),
        {"type": "status", "phase": "turn_start", "turn": 1},
        {
            "type": "final",
            "sessionId": session_id,
            "reason": {"kind": "completed"} if reason is None else reason,
            "text": final_text,
        },
    ]
    stdout = "".join(json.dumps(event) + "\n" for event in events)
    return subprocess.CompletedProcess(
        args=["dsh"],
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
    )


class DshAgentsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.workdir = Path(self.tempdir.name)
        self.log_dir = self.workdir / ".cache" / "dsh_logs"
        self.env_patch = patch.dict(
            os.environ,
            {
                "AGENTXGB_DSH_LOG_PROMPTS": "",
                "AGENTXGB_DSH_LOG_DIR": str(self.log_dir),
            },
        )
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)

    def common_kwargs(self) -> dict:
        return {
            "dsh_bin": sys.executable,
            "workdir": self.workdir,
            "log_dir": self.log_dir,
            "timeout_s": 30,
        }

    def logs(self) -> list[Path]:
        if not self.log_dir.exists():
            return []
        return sorted(self.log_dir.glob("*.json"))

    def test_run_agent_success_command_env_and_log(self) -> None:
        process = completed_process(final_text=json.dumps(namer_output()))
        with patch.object(dsh_agents.subprocess, "run", return_value=process) as run:
            result = dsh_agents.run_agent(
                "namer",
                namer_payload(),
                **self.common_kwargs(),
            )

        self.assertEqual(result, namer_output())
        command = run.call_args.args[0]
        self.assertEqual(
            command,
            [
                sys.executable,
                "--profile",
                "agentxgb",
                "--json",
                "--permission-mode",
                "read-only",
                "--approval-policy",
                "never",
                "-",
            ],
        )
        kwargs = run.call_args.kwargs
        self.assertEqual(kwargs["env"]["AGENTXGB_PRESET"], "agentxgb-namer")
        self.assertEqual(kwargs["env"]["AGENTXGB_API_KEY"], "magpie")
        self.assertEqual(kwargs["cwd"], str(self.workdir.resolve()))
        self.assertTrue(kwargs["text"])
        self.assertTrue(kwargs["capture_output"])
        self.assertIn("example-shop.com", kwargs["input"])
        self.assertIn("Return only the JSON object", kwargs["input"])

        logs = self.logs()
        self.assertEqual(len(logs), 1)
        log_text = logs[0].read_text(encoding="utf-8")
        record = json.loads(log_text)
        self.assertEqual(record["preset"], "agentxgb-namer")
        self.assertEqual(record["session_id"], "session-test")
        self.assertEqual(record["returncode"], 0)
        self.assertEqual(record["data"], namer_output())
        self.assertEqual(record["validation"], "ok")
        self.assertNotIn("DO-NOT-LOG-THIS-PROMPT", log_text)

    def test_detailed_run_exposes_metadata(self) -> None:
        process = completed_process(final_text=json.dumps(namer_output()))
        with patch.object(dsh_agents.subprocess, "run", return_value=process):
            run = dsh_agents.run_agent_detailed(
                "agentxgb-namer",
                namer_payload(),
                **self.common_kwargs(),
            )
        self.assertEqual(run.preset, "agentxgb-namer")
        self.assertEqual(run.session_id, "session-test")
        self.assertEqual(run.data, namer_output())
        self.assertIsNotNone(run.log_path)
        self.assertTrue(run.log_path.exists())
        self.assertGreaterEqual(run.duration_s, 0)

    def test_string_payload_is_passed_verbatim(self) -> None:
        prompt = "Return the reviewer verdict for this already-formatted input."
        process = completed_process(final_text=json.dumps(reviewer_output()))
        with patch.object(dsh_agents.subprocess, "run", return_value=process) as run:
            result = dsh_agents.run_agent(
                "reviewer",
                prompt,
                **self.common_kwargs(),
            )
        self.assertEqual(result, reviewer_output())
        self.assertEqual(run.call_args.kwargs["input"], prompt)

    def test_resolve_preset_accepts_role_and_full_id(self) -> None:
        self.assertEqual(dsh_agents.resolve_preset("proposer"), "agentxgb-proposer")
        self.assertEqual(
            dsh_agents.resolve_preset("agentxgb-reviewer"),
            "agentxgb-reviewer",
        )
        with self.assertRaises(dsh_agents.DshConfigurationError):
            dsh_agents.resolve_preset("unknown")

    def test_build_prompt_rejects_empty_and_non_json_values(self) -> None:
        with self.assertRaises(dsh_agents.DshConfigurationError):
            dsh_agents.build_prompt("namer", "   ")
        with self.assertRaises(dsh_agents.DshConfigurationError):
            dsh_agents.build_prompt("namer", {"bad": float("nan")})
        with self.assertRaises(TypeError):
            dsh_agents.build_prompt("namer", ["not", "a", "mapping"])

    def test_invalid_json_response_raises_and_logs_error(self) -> None:
        process = completed_process(final_text="```json\n{}\n```")
        with patch.object(dsh_agents.subprocess, "run", return_value=process):
            with self.assertRaises(dsh_agents.DshInvalidJSONError) as caught:
                dsh_agents.run_agent("namer", namer_payload(), **self.common_kwargs())
        self.assertIn("not strict JSON", str(caught.exception))
        self.assertIsNotNone(caught.exception.log_path)
        record = json.loads(caught.exception.log_path.read_text(encoding="utf-8"))
        self.assertEqual(record["error"]["type"], "DshInvalidJSONError")

    def test_nan_response_is_rejected_as_non_standard_json(self) -> None:
        process = completed_process(final_text='{"schema_version": NaN}')
        with patch.object(dsh_agents.subprocess, "run", return_value=process):
            with self.assertRaises(dsh_agents.DshInvalidJSONError):
                dsh_agents.run_agent("namer", namer_payload(), **self.common_kwargs())

    def test_nonzero_exit_raises_process_error(self) -> None:
        process = completed_process(
            final_text="",
            returncode=1,
            stderr="dsh: TRANSPORT: gateway unavailable\n",
            reason={"kind": "error"},
        )
        with patch.object(dsh_agents.subprocess, "run", return_value=process):
            with self.assertRaises(dsh_agents.DshProcessError) as caught:
                dsh_agents.run_agent("namer", namer_payload(), **self.common_kwargs())
        self.assertEqual(caught.exception.returncode, 1)
        self.assertIn("gateway unavailable", str(caught.exception))
        self.assertIsNotNone(caught.exception.log_path)
        record = json.loads(caught.exception.log_path.read_text(encoding="utf-8"))
        self.assertEqual(record["returncode"], 1)
        self.assertEqual(record["error"]["type"], "process_error")

    def test_timeout_raises_timeout_error_and_logs(self) -> None:
        timeout = subprocess.TimeoutExpired(
            cmd=["dsh"],
            timeout=30,
            output="partial output",
            stderr="still waiting",
        )
        with patch.object(dsh_agents.subprocess, "run", side_effect=timeout):
            with self.assertRaises(dsh_agents.DshTimeoutError) as caught:
                dsh_agents.run_agent("namer", namer_payload(), **self.common_kwargs())
        self.assertIsNotNone(caught.exception.log_path)
        record = json.loads(caught.exception.log_path.read_text(encoding="utf-8"))
        self.assertEqual(record["error"]["type"], "timeout")
        self.assertEqual(record["stdout"], "partial output")
        self.assertEqual(record["stderr"], "still waiting")

    def test_missing_final_event_is_protocol_error(self) -> None:
        process = subprocess.CompletedProcess(
            args=["dsh"],
            returncode=0,
            stdout=json.dumps({"type": "session", "sessionId": "s"}) + "\n",
            stderr="",
        )
        with patch.object(dsh_agents.subprocess, "run", return_value=process):
            with self.assertRaises(dsh_agents.DshProtocolError) as caught:
                dsh_agents.run_agent("namer", namer_payload(), **self.common_kwargs())
        self.assertIn("without a final event", str(caught.exception))
        self.assertIsNotNone(caught.exception.log_path)

    def test_malformed_stdout_line_is_protocol_error(self) -> None:
        process = subprocess.CompletedProcess(
            args=["dsh"],
            returncode=0,
            stdout="not-json\n",
            stderr="",
        )
        with patch.object(dsh_agents.subprocess, "run", return_value=process):
            with self.assertRaises(dsh_agents.DshProtocolError) as caught:
                dsh_agents.run_agent("namer", namer_payload(), **self.common_kwargs())
        self.assertIn("stdout line 1", str(caught.exception))

    def test_mismatched_session_ids_is_protocol_error(self) -> None:
        process = completed_process(final_text=json.dumps(namer_output()))
        process.stdout = process.stdout.replace('"sessionId": "session-test"', '"sessionId": "session-final"', 1)
        with patch.object(dsh_agents.subprocess, "run", return_value=process):
            with self.assertRaises(dsh_agents.DshProtocolError) as caught:
                dsh_agents.run_agent("namer", namer_payload(), **self.common_kwargs())
        self.assertIn("does not match", str(caught.exception))

    def test_non_completed_final_reason_is_run_error(self) -> None:
        process = completed_process(
            final_text="",
            reason={"kind": "error", "error": {"code": "TRANSPORT", "message": "boom"}},
        )
        with patch.object(dsh_agents.subprocess, "run", return_value=process):
            with self.assertRaises(dsh_agents.DshRunError) as caught:
                dsh_agents.run_agent("namer", namer_payload(), **self.common_kwargs())
        self.assertEqual(caught.exception.reason["kind"], "error")

    def test_role_schema_failures_are_explicit(self) -> None:
        cases = [
            ("proposer", proposer_output(), "proposer"),
            ("namer", namer_output(), "namer"),
            ("reviewer", reviewer_output(), "reviewer"),
        ]
        for role, valid, _ in cases:
            with self.subTest(role=role):
                broken = json.loads(json.dumps(valid))
                if role == "proposer":
                    broken["proposals"][0]["op"] = "invent"
                    payload = {"task_id": "T-1"}
                elif role == "namer":
                    broken["counter_examples"] = []
                    payload = namer_payload()
                else:
                    broken["verdicts"] = []
                    payload = reviewer_payload()

                process = completed_process(final_text=json.dumps(broken))
                with patch.object(dsh_agents.subprocess, "run", return_value=process):
                    with self.assertRaises(dsh_agents.DshSchemaError) as caught:
                        dsh_agents.run_agent(role, payload, **self.common_kwargs())
                self.assertIsNotNone(caught.exception.log_path)
                record = json.loads(caught.exception.log_path.read_text(encoding="utf-8"))
                self.assertEqual(record["error"]["type"], "DshSchemaError")

    def test_reviewer_requires_exact_sample_ids_and_matching_label_id(self) -> None:
        missing = reviewer_output()
        missing["verdicts"][0]["sample_id"] = "S-OTHER"
        with self.assertRaises(dsh_agents.DshSchemaError):
            dsh_agents.validate_role_result("reviewer", missing, reviewer_payload())

        wrong_label = reviewer_output()
        wrong_label["label_id"] = "L-OTHER"
        with self.assertRaises(dsh_agents.DshSchemaError):
            dsh_agents.validate_role_result("reviewer", wrong_label, reviewer_payload())

    def test_validators_accept_public_fixtures(self) -> None:
        dsh_agents.validate_role_result("proposer", proposer_output(), {"task_id": "T-1"})
        dsh_agents.validate_role_result("namer", namer_output(), namer_payload())
        dsh_agents.validate_role_result("reviewer", reviewer_output(), reviewer_payload())

    def test_prompt_logging_is_opt_in(self) -> None:
        process = completed_process(final_text=json.dumps(namer_output()))
        with patch.dict(os.environ, {"AGENTXGB_DSH_LOG_PROMPTS": "1"}):
            with patch.object(dsh_agents.subprocess, "run", return_value=process):
                dsh_agents.run_agent("namer", namer_payload(), **self.common_kwargs())
        record = json.loads(self.logs()[0].read_text(encoding="utf-8"))
        self.assertIn("DO-NOT-LOG-THIS-PROMPT", record["prompt"])

    def test_cli_payload_file_outputs_json(self) -> None:
        payload_file = self.workdir / "payload.json"
        payload_file.write_text(json.dumps(namer_payload()), encoding="utf-8")
        process = completed_process(final_text=json.dumps(namer_output()))
        stdout = io.StringIO()
        with patch.object(dsh_agents.subprocess, "run", return_value=process):
            with contextlib.redirect_stdout(stdout):
                exit_code = dsh_agents.main(
                    [
                        "--role",
                        "namer",
                        "--payload-file",
                        str(payload_file),
                        "--dsh-bin",
                        sys.executable,
                        "--workdir",
                        str(self.workdir),
                        "--log-dir",
                        str(self.log_dir),
                    ]
                )
        self.assertEqual(exit_code, 0)
        self.assertEqual(json.loads(stdout.getvalue()), namer_output())


if __name__ == "__main__":
    unittest.main()
