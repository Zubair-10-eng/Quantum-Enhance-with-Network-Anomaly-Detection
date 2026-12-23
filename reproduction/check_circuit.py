"""Compare the exact simulators with circuit definitions from the original notebook."""
import json
import re

import numpy as np
import pennylane as qml

from paths import ROOT
from projected_map import projected_embeddings
from train_esa import feature_map

def main():
    notebook_path = ROOT.parent / "ZZ_trainalbe(SNT With PCA).ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8-sig"))
    source = "\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code")
    start = source.index('N_QUBITS = 8\ndev = qml.device')
    end = re.search(r'^print\(".*Quantum circuits defined"\)', source[start:], re.MULTILINE)
    if end is None:
        raise ValueError("Cannot find the notebook circuit definition block")
    namespace = {"qml": qml}
    exec(compile(source[start:start + end.start()], str(notebook_path), "exec"), namespace)
    rng = np.random.default_rng(42)
    angles = rng.uniform(0, 2 * np.pi, (8, 8))
    parameters = rng.uniform(-0.1, 0.1, 128)
    cases = (
        ("fixed", None, namespace["zz_fixed_enhanced"], ()),
        ("trainable", parameters, namespace["zz_trainable_enhanced"], (parameters,)),
    )
    for name, params, circuit, circuit_args in cases:
        expected = np.asarray([circuit(row, *circuit_args) for row in angles])
        np.testing.assert_allclose(feature_map(angles, params), expected, rtol=0, atol=1e-12)
        np.testing.assert_allclose(projected_embeddings(angles, params), expected, rtol=0, atol=1e-12)
        print(f"{name}: both simulators agree with the notebook on the verification inputs.")

if __name__ == "__main__":
    main()
