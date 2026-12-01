"""Provide composition inputs and target definitions for perovskite screening."""
from pathlib import Path
import json
import os

from ase.data import atomic_numbers, atomic_masses, covalent_radii
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
_data_config = ROOT / "data_source.json"
_configured_path = json.loads(_data_config.read_text(encoding="utf-8"))["directory"] if _data_config.exists() else "data"
DATA = Path(os.environ.get("PEROVSKITE_DATA", str(ROOT / _configured_path))).resolve()
RESULTS = ROOT / "results"
SEED = 20261128
X_LEVELS = ["O3", "NO2", "FO2", "N2O", "N3", "O2S", "FNO"]
X_COUNTS = {"O3": [3, 0, 0, 0], "NO2": [2, 1, 0, 0], "FO2": [2, 0, 1, 0],
            "N2O": [1, 2, 0, 0], "N3": [0, 3, 0, 0], "O2S": [2, 0, 0, 1], "FNO": [1, 1, 1, 0]}
GROUPS = ["Li Na K Rb Cs", "Be Mg Ca Sr Ba", "Sc Y La", "Ti Zr Hf", "V Nb Ta", "Cr Mo W",
          "Mn Re", "Fe Ru Os", "Co Rh Ir", "Ni Pd Pt", "Cu Ag Au", "Zn Cd Hg", "B Al Ga In Tl",
          "Si Ge Sn Pb", "As Sb Bi", "Te"]
GROUP = {symbol: i + 1 for i, group in enumerate(GROUPS) for symbol in group.split()}


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def load(name):
    return pd.read_csv(DATA / name)


def violation(properties):
    values = np.asarray(properties)
    ef, gap, vbm, cbm = values.T
    deviations = np.column_stack([ef - .21, 1.4 - gap, gap - 3.1, 5.73 - vbm, cbm - 4.5])
    return np.square(np.maximum(deviations, 0) / .5).sum(axis=1)


class CompositionFeatures:
    """Uses declared composition taxonomy and fixed elemental data, never sample labels."""
    def __init__(self, elements):
        self.elements = sorted(elements)
        self.element_index = {e: i for i, e in enumerate(self.elements)}
        self.x_index = {x: i for i, x in enumerate(X_LEVELS)}
        self.atomic = {}
        for element in self.elements:
            z = atomic_numbers[element]
            period = int(np.searchsorted([2, 10, 18, 36, 54, 86, 118], z, side="left") + 1)
            self.atomic[element] = np.array([z, atomic_masses[z], covalent_radii[z], GROUP[element], period])

    def transform(self, frame, kind="numeric"):
        ai = frame.A.map(self.element_index).to_numpy()
        bi = frame.B.map(self.element_index).to_numpy()
        xi = frame.X.map(self.x_index).to_numpy()
        if np.any(pd.isna(ai)) or np.any(pd.isna(bi)) or np.any(pd.isna(xi)):
            raise ValueError("Unknown composition level")
        a = np.stack(frame.A.map(self.atomic))
        b = np.stack(frame.B.map(self.atomic))
        stoichiometry = np.array([X_COUNTS[x] for x in frame.X]) / 3
        numeric = np.column_stack([a, b, a - b, a + b, a[:, 2] / b[:, 2],
                                   np.equal(ai, bi).astype(float), stoichiometry])
        if kind == "numeric":
            return np.column_stack([ai, bi, xi, numeric]).astype(float)
        eye = np.eye(len(self.elements))
        return np.column_stack([eye[ai.astype(int)], eye[bi.astype(int)], np.eye(len(X_LEVELS))[xi.astype(int)], numeric])

    def save(self, path):
        save_json(path, {"elements": self.elements, "X_levels": X_LEVELS,
                         "source": "ASE 3.26.0 atomic number, mass and covalent radius; periodic group/period; declared X stoichiometry",
                         "composition_columns": ["A", "B", "X"]})
