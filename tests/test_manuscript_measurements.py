#!/usr/bin/env python3
"""Regression: launcher memory must not contaminate simulation peak RSS."""

import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "runner", ROOT / "benchmarks/run_manuscript_experiments.py"
)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)

with tempfile.TemporaryDirectory(prefix="dyson-rss-regression-") as directory:
    out = Path(directory)
    source = out / "probe.c"
    source.write_text(
        "#include <stdio.h>\n#include <sys/resource.h>\n"
        "#include <stdlib.h>\n#include <unistd.h>\n"
        "int main(int argc,char **argv) {"
        "if(argc>11 && atoi(argv[2])==9999) {"
        'FILE *f=fopen(argv[11],"w"); fprintf(f,"%d",getpid()); fclose(f); sleep(10); }'
        "struct rusage u; getrusage(RUSAGE_SELF,&u);"
        'printf("{\\"peak_rss_kib\\":%ld}\\n",u.ru_maxrss); return 0; }\n'
    )
    binary = out / "probe"
    subprocess.run(["cc", str(source), "-o", str(binary)], check=True)
    # Touch enough parent memory to exceed the probe's entire resident set.
    padding = bytearray(64 * 1024**2)
    plain = json.loads(subprocess.check_output([str(binary)], text=True))
    config = dict(
        name="probe",
        method="hybrid",
        dt=0.1,
        steps=1,
        K=2,
        D=2,
        r=1,
        xi=0.5,
        beta=5.0,
        levels=2,
        threads=1,
        panels=32,
        model="spin",
    )
    runner.run(config, out, binary, False)
    path = out / "probe.json"
    record = json.loads(path.read_text())
    assert record["peak_rss_scope"] == runner.RSS_SCOPE
    assert record["measurement"]["peak_rss_kib"] == int((out / "probe.rss").read_text())
    assert plain["peak_rss_kib"] > 48 * 1024, plain
    assert record["measurement"]["peak_rss_kib"] < plain["peak_rss_kib"] / 4, record
    original = path.read_bytes()
    runner.run(config, out, binary, False)
    assert path.read_bytes() == original
    del record["peak_rss_scope"]
    path.write_text(json.dumps(record))
    try:
        runner.run(config, out, binary, False)
    except ValueError as error:
        assert "Legacy RSS measurement" in str(error)
    else:
        raise AssertionError("Legacy peak RSS was silently reused")
    config.update(name="timeout", steps=9999, timeout=0.1)
    try:
        runner.run(config, out, binary, False)
    except subprocess.CalledProcessError:
        pass
    else:
        raise AssertionError("Simulation timeout did not fail")
    record = json.loads((out / "timeout.json").read_text())
    assert record["timed_out"] and record["returncode"] != 0
    child = int((out / "timeout.csv").read_text())
    status = Path(f"/proc/{child}/status")
    assert (
        not status.exists() or "State:\tZ" in status.read_text()
    ), "Orphaned simulation is still running"
    print(
        "PASS: isolated RSS, external record, valid cache, legacy-cache rejection, timeout cleanup"
    )
