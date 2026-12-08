"""local_pipeline.sh power/network gate (2026-11-28). On 11-23, 11-25 and
11-26 the run woke with no internet (the Mac packed away) and every online
step failed, the failure email included. The gate waits for AC power and the
network, and gives up quietly at the deadline."""

import re
import subprocess
from pathlib import Path

SCRIPT = (Path(__file__).resolve().parent.parent / "code" / "local_pipeline.sh").read_text()
BLOCK = SCRIPT[SCRIPT.index("# ── Power and network"):SCRIPT.index('cd "$PROJECT_ROOT"\n\n# ── Step 1')]


def run(stubs, extra=""):
    """Run the gate block with stubbed checks and no real sleeping."""
    src = ("set -euo pipefail\nlog() { echo \"LOG $*\"; }\nsleep() { :; }\n"
           + BLOCK.replace('GATE_DEADLINE="23:30"', 'GATE_DEADLINE="${TEST_DEADLINE}"')
           + "\n" + stubs + "\n" + extra + "\necho REACHED_STEPS\n")
    # stubs must override the functions the block defines, so define them after it
    src = src.replace("\nlog \"=== Local pipeline starting ===\"", "\n" + stubs + "\nlog \"=== Local pipeline starting ===\"")
    import tempfile
    root = tempfile.mkdtemp()
    (Path(root) / "data").mkdir()
    r = subprocess.run(["bash", "-c", src], capture_output=True, text=True,
                       env={"PATH": "/usr/bin:/bin", "TEST_DEADLINE": extra_deadline(extra),
                            "PROJECT_ROOT": root})
    r.marker = (Path(root) / "data" / ".last_skipped_run")
    return r


def extra_deadline(extra):
    m = re.search(r"#DEADLINE=(\S+)", extra)
    return m.group(1) if m else "00:00"


def test_on_battery_past_the_deadline_skips_quietly():
    r = run("on_ac_power() { return 1; }\nnetwork_up() { return 1; }", "#DEADLINE=00:00")
    assert r.returncode == 0
    assert "Skipped: on battery, network down" in r.stdout and "REACHED_STEPS" not in r.stdout
    assert r.marker.read_text().strip().endswith("|on battery, network down")


def test_on_power_with_network_starts_at_once():
    r = run("on_ac_power() { return 0; }\nnetwork_up() { return 0; }", "#DEADLINE=00:00")
    assert r.returncode == 0 and "REACHED_STEPS" in r.stdout and "Waiting" not in r.stdout


def test_power_alone_is_not_enough():
    r = run("on_ac_power() { return 0; }\nnetwork_up() { return 1; }", "#DEADLINE=00:00")
    assert "Skipped: on AC power, network down" in r.stdout


def test_waits_then_starts_when_power_arrives():
    stubs = ('n=0\non_ac_power() { n=$((n+1)); (( n > 4 )); }\nnetwork_up() { return 0; }')
    r = run(stubs, "#DEADLINE=23:59")
    assert "Waiting for AC power and network" in r.stdout
    assert "AC power and network OK" in r.stdout and "REACHED_STEPS" in r.stdout


def test_manual_override_skips_the_gate():
    r = subprocess.run(["bash", "-c", "PIPELINE_SKIP_GATE=1\n" + "set -euo pipefail\nlog() { echo \"LOG $*\"; }\n"
                        + BLOCK + "\non_ac_power() { return 1; }\necho REACHED_STEPS\n"],
                       capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"})
    assert "REACHED_STEPS" in r.stdout


def test_every_online_step_waits_for_the_network():
    for step in ("Step 1 (download clips)", "Step 5 (surf predictors)", "Step 9 (daily chart)",
                 "Step 10 (evening report)", "Step 6d (rain forecast)"):
        assert f'run_online_step "{step}"' in SCRIPT
    assert 'run_step "Step 4 (detection)"' in SCRIPT      # offline steps do not wait


def test_a_skip_leaves_a_marker_the_next_email_reports(tmp_path):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
    import email_daily_report as er
    assert 'echo "$(date \'+%Y-%m-%d\')|${state}" > "$PROJECT_ROOT/data/.last_skipped_run"' in SCRIPT
    m = tmp_path / ".last_skipped_run"
    assert er.skipped_run_note(m) == ""
    m.write_text("2026-11-25|on battery, network down\n")
    note = er.skipped_run_note(m)
    assert "Wed Nov 25 run was skipped (on battery, network down" in note and "forecast was not made" in note


def test_deadline_works_with_gnu_date_too():
    """F57: `date -j -f` is macOS only; CI runs on Linux. Both forms must be there."""
    assert "date -j -f" in BLOCK and "date -d" in BLOCK


def _run_remind(stubs):
    src = ("set -euo pipefail\nlog() { echo \"LOG $*\"; }\nsleep() { :; }\nPYTHON=echo\n"
           + BLOCK.replace('GATE_DEADLINE="23:30"', 'GATE_DEADLINE="23:59"')
                  .replace("GATE_REMIND_AFTER_SEC=1800", "GATE_REMIND_AFTER_SEC=0"))
    src = src.replace("\nlog \"=== Local pipeline starting ===\"", "\n" + stubs + "\nlog \"=== Local pipeline starting ===\"")
    import tempfile
    root = tempfile.mkdtemp()
    return subprocess.run(["bash", "-c", src + "\necho REACHED_STEPS\n"], capture_output=True, text=True,
                          env={"PATH": "/usr/bin:/bin", "PROJECT_ROOT": root}).stdout


def test_on_battery_with_network_sends_one_plug_in_reminder():
    """2026-12-07: the run waited two hours on battery with nothing said."""
    out = _run_remind('n=0\non_ac_power() { n=$((n+1)); (( n > 6 )); }\nnetwork_up() { return 0; }')
    assert out.count("send_email.py") == 1 and "plug in the laptop" in out
    assert "Sent the plug-in reminder" in out and "REACHED_STEPS" in out


def test_no_reminder_without_network():
    out = _run_remind('n=0\non_ac_power() { n=$((n+1)); (( n > 6 )); }\n'
                      'm=0\nnetwork_up() { m=$((m+1)); (( n > 6 )); }')
    assert "send_email.py" not in out and "REACHED_STEPS" in out
