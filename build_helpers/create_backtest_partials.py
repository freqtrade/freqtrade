"""
Regenerate the backtesting output shown in docs/backtesting.md.

Runs the sample strategy against freshly downloaded data in a temporary user directory,
and writes the result to partial files, which are included in the documentation.
Requires network access to the exchange configured in tests/testdata/config.tests.usdt.json.
"""

import os
import subprocess  # noqa: S404, RUF100
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def _run_freqtrade(*args: str, capture: bool = False) -> str:
    """
    Run freqtrade from the repository root.
    :param capture: Return stdout with a fixed width instead of printing to the terminal.
        Don't use this for commands with relevant progress output. Progress bars would use the
        fixed width, too - which breaks them on narrower terminals.
    """
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("FREQTRADE__")}
    if capture:
        # Fixed width and no colors for consistent output formatting
        env.update({"COLUMNS": "200", "NO_COLOR": "1", "PYTHONIOENCODING": "utf-8"})
    result = subprocess.run(
        [sys.executable, "-m", "freqtrade", *args],
        cwd=Path(__file__).parents[1],
        env=env,
        check=False,
        capture_output=capture,
        encoding="utf-8",
    )
    if result.returncode != 0:
        if capture:
            print(result.stdout, result.stderr, sep="\n", file=sys.stderr)
        sys.exit(f"freqtrade {args[0]} failed.")
    return result.stdout or ""


def _find_line(lines: list[str], text: str, start: int = 0) -> int:
    for idx, line in enumerate(lines[start:], start):
        if text in line:
            return idx
    raise RuntimeError(f"Could not find '{text}' in the backtesting output.")


def _write_partial_file(name: str, lines: list[str]):
    content = "\n".join(lines)
    file = Path(__file__).parents[1] / "docs/includes" / name
    file.write_text(f"``` output\n{content}\n```\n", encoding="utf-8", newline="\n")
    print(f"Updated {file}")


def _run_backtest() -> str:
    with TemporaryDirectory(prefix="freqtrade_docs_") as userdir:
        _run_freqtrade("create-userdir", "--userdir", userdir)

        # Enable shorting to have both long and short trades in the output
        strategy = Path(userdir) / "strategies/sample_strategy.py"
        content = strategy.read_text(encoding="utf-8")
        if "can_short: bool = False" not in content:
            raise RuntimeError("Could not enable shorting in the sample strategy.")
        strategy.write_text(
            content.replace("can_short: bool = False", "can_short: bool = True"), encoding="utf-8"
        )

        common = ["--config", "tests/testdata/config.tests.usdt.json", "--userdir", userdir]
        # Download additional days to cover the strategy's startup candles
        _run_freqtrade("download-data", *common, "-t", "5m", "--timerange", "20250625-20250801")
        print("Running backtest ...")
        return _run_freqtrade(
            "backtesting",
            *common,
            "--strategy",
            "SampleStrategy",
            "--cache",
            "none",
            "--timerange",
            "20250701-20250801",
            "--breakdown",
            "week",
            "weekday",
            capture=True,
        )


def create_backtest_partials():
    lines = [line.rstrip() for line in _run_backtest().rstrip().splitlines()]

    # Skip everything before the first table (e.g. progress bars)
    report = lines[_find_line(lines, "BACKTESTING REPORT") :]

    # Breakdowns are documented separately - so they're not part of the main report
    breakdown_start = _find_line(report, "WEEK BREAKDOWN")
    breakdown_end = _find_line(report, "└", _find_line(report, "WEEKDAY BREAKDOWN")) + 1
    breakdown = report[breakdown_start:breakdown_end]
    del report[breakdown_start:breakdown_end]

    total = _find_line(report, " TOTAL ")
    summary_start = _find_line(report, "SUMMARY METRICS")
    summary_end = _find_line(report, "└", summary_start)

    _write_partial_file("backtesting-report.md", report)
    _write_partial_file("backtesting-report-total.md", [report[total]])
    _write_partial_file("backtesting-report-summary.md", report[summary_start : summary_end + 1])
    _write_partial_file("backtesting-report-breakdown.md", breakdown)


if __name__ == "__main__":
    create_backtest_partials()
