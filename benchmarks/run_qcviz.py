# -*- coding: utf-8 -*-
"""run_qcviz.py - quantum circuit viz x Rust renderer full chain (engineering)."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import subprocess, sys
from pathlib import Path

ROOT = _Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "qis_virt_lab"))

RENDERER = ROOT / "target" / "debug" / "qcviz-render.exe"
OUT = ROOT / "qcviz_rs" / "out"

def main() -> int:
    from truecore import TrueCore
    from qbase import QuantumBase
    from circuits import bell_circuit, kuramoto_wave_circuit
    OUT.mkdir(parents=True, exist_ok=True)
    core = TrueCore(engine="qis_top")
    print("== qcviz full chain (circuit -> base/RTL -> Rust SVG renderer) ==")
    cases = [
        ("bell", "Bell state: H(q0) CNOT(q0,q1) MEAS", 2, "gate"),
        ("wave", "Weave OS wave kernel: QQ..TTC BARRIER", 2, "wave"),
    ]
    made = []
    for key, title, qubits, kind in cases:
        base = QuantumBase(qubits=256)
        results, ops = [], []
        if kind == "gate":
            c = bell_circuit()
            probe = c.run_base(base, seed=42)
            results.append("concurrence=%.4f" % probe["concurrence"])
            results.append("entangled=%d" % probe["entangled"])
            results.append("mean_coherence=%.6f" % probe["mean_coherence"])
            for op in c.ops:
                if op.gate == "CNOT":
                    ops.append(("CNOT", op.qubit, op.control, 0, "gate"))
                elif op.gate == "MEAS":
                    ops.append(("MEAS", op.qubit, -1, 0, "meas"))
                else:
                    ops.append((op.gate, op.qubit, -1, 0, "gate"))
        else:
            c = kuramoto_wave_circuit(seed=7)
            res = core.run_words(c.to_chain("w").words())
            results.append("rtl_cycles=%d" % res.get("cycles", 0))
            results.append("rtl_halted=%d" % res.get("halted", 0))
            for op in c.ops:
                if op.name == "BARRIER":
                    ops.append(("BARRIER", 0, -1, 0, "sys"))
                else:
                    ops.append((op.name, 0, -1, op.imm, "wave"))
        lines = ["title " + title, "qubits %d" % qubits]
        for r in results:
            lines.append("result " + r)
        for (n, q, ctl, imm, k) in ops:
            lines.append("op %s %d 0 %d %d %s" % (n, q, ctl, imm, k))
        spec_path = OUT / ("circuit_%s.spec.txt" % key)
        svg_path = OUT / ("circuit_%s.svg" % key)
        spec_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        r = subprocess.run([str(RENDERER), str(spec_path), str(svg_path)],
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=60)
        print("[%s] rc=%d %s" % (key, r.returncode, (r.stdout or r.stderr).strip()))
        assert r.returncode == 0 and svg_path.exists(), (r.stdout, r.stderr)
        made.append(str(svg_path))
    # self-contained viewer embedding the SVG
    svg = (OUT / "circuit_bell.svg").read_text(encoding="utf-8")
    html = [
        "<!doctype html><html><head><meta charset=\"utf-8\"><title>qcviz</title>",
        "<style>body{background:#0b0f1a;color:#e8eefc;font-family:monospace;margin:24px}",
        ".note{color:#64748b;font-size:12px;margin:6px 0}</style></head><body>",
        "<h2 style=\"color:#fbbf24\">qcviz - Rust SVG renderer output</h2>",
        svg,
        "<div class=\"note\">open qcviz_rs/out/circuit_wave.svg for the wave kernel circuit</div>",
        "</body></html>",
    ]
    (OUT / "viewer.html").write_text("\n".join(html), encoding="utf-8")
    print("artifacts: %s" % ", ".join(made))
    print("viewer: %s" % (OUT / "viewer.html"))
    print("QCVIZ-OS-OK")
    return 0

if __name__ == "__main__":
    sys.exit(main())