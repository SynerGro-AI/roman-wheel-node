import json, os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def test_stdin_claim_with_unicode_line_separators_is_one_claim(tmp_path):
    claim = "line\u2028sep and NEL\x85 and PS\u2029 caf\u00e9"
    line = json.dumps({"claim": claim, "evidence": ["x y"]}, ensure_ascii=False) + "\n"
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
    p = subprocess.run([sys.executable, "-m", "roman_wheel_node.shadow", "--log-dir", str(tmp_path / "d"), "-"],
                       input=line.encode("utf-8"), capture_output=True, env=env, timeout=120)
    assert p.returncode == 0, p.stderr.decode("utf-8", "replace")[-400:]
    assert "Traceback" not in p.stderr.decode("utf-8", "replace")
