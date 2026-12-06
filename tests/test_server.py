import anyio
import pytest

from tokenwatt import cli, server

EXPECTED = {"gpu_info", "list_models", "bench", "sweep_start", "job_status", "job_result",
            "job_cancel", "recommend", "history", "power_sweep_start", "export"}


def test_tools_registered():
    tools = anyio.run(server.mcp.list_tools)
    assert {t.name for t in tools} == EXPECTED


def test_unknown_job_is_error_not_crash():
    assert "error" in server.job_status("nope")
    assert "error" in server.job_result("nope")


def test_cli_help_exits_zero(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["--help"])
    assert e.value.code == 0
    assert "bench" in capsys.readouterr().out


def test_cli_ollama_down_returns_2(monkeypatch, capsys):
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:1")
    assert cli.main(["models"]) == 2
    assert "not running" in capsys.readouterr().err
