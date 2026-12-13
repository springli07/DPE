"""Anchored half-space rules with explicit class pairs and support radii."""

from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class RuleBank:
    anchors: np.ndarray
    normals: np.ndarray
    classes: np.ndarray
    radii: np.ndarray

    def __post_init__(self):
        anchors = np.array(self.anchors, dtype=np.float64, copy=True)
        normals = np.array(self.normals, dtype=np.float64, copy=True)
        classes = np.array(self.classes, copy=True)
        radii = np.array(self.radii, dtype=np.float64, copy=True)
        if anchors.ndim != 2 or not anchors.size or normals.shape != anchors.shape:
            raise ValueError("Anchors and normals must be nonempty arrays of shape (rules, dimensions)")
        n = len(anchors)
        if classes.shape != (n, 2) or radii.shape != (n,):
            raise ValueError("Classes must have shape (rules, 2), radii (rules,)")
        if not np.issubdtype(classes.dtype, np.integer):
            raise ValueError("Class labels must be integers")
        if (not np.isfinite(anchors).all() or not np.isfinite(normals).all()
                or not np.isfinite(radii).all() or (radii <= 0).any()):
            raise ValueError("Rule geometry must be finite, with positive radii")
        if (anchors < 0).any() or (anchors > 1).any():
            raise ValueError("Anchors must lie within the image domain [0, 1]")
        if (classes < 0).any() or (classes[:, 0] == classes[:, 1]).any():
            raise ValueError("Each rule requires two distinct nonnegative classes")
        norms = np.linalg.norm(normals, axis=1)
        if (norms == 0).any() or not np.isfinite(norms).all():
            raise ValueError("Directions must have finite nonzero norm")
        for name, value in (("anchors", anchors), ("normals", normals / norms[:, None]),
                            ("classes", classes.astype(np.int64)), ("radii", radii)):
            value.flags.writeable = False
            object.__setattr__(self, name, value)

    @classmethod
    def load(cls, filename):
        with np.load(filename, allow_pickle=False) as data:
            if set(data.files) != {"anchors", "normals", "classes", "radii"}:
                raise ValueError("Rule NPZ must contain anchors, normals, classes, radii")
            return cls(**{key: data[key] for key in data.files})

    def save(self, filename):
        filename = Path(filename)
        if filename.suffix != ".npz":
            raise ValueError("Rule bank filename must end in .npz")
        np.savez_compressed(filename, anchors=self.anchors, normals=self.normals,
                            classes=self.classes, radii=self.radii)

    def assign(self, inputs):
        """Return nearest eligible row and prediction; ties prefer smaller row index.

        A point outside every anchor ball receives row=-1 and prediction=-1.
        A point on the hyperplane belongs to the positive class.
        """
        inputs = np.asarray(inputs, dtype=np.float64)
        if inputs.ndim != 2 or inputs.shape[1] != self.anchors.shape[1]:
            raise ValueError("Input dimensionality must match flattened anchors")
        if not np.isfinite(inputs).all() or (inputs < 0).any() or (inputs > 1).any():
            raise ValueError("Inputs must be finite pixel values in [0, 1]")
        chosen = np.full(len(inputs), -1, dtype=np.int64)
        distance = np.full(len(inputs), np.inf)
        for row, (anchor, radius) in enumerate(zip(self.anchors, self.radii)):
            norms = np.linalg.norm(inputs - anchor, axis=1)
            eligible = (norms <= radius) & (norms < distance)
            chosen[eligible] = row
            distance[eligible] = norms[eligible]
        predicted = np.full(len(inputs), -1, dtype=np.int64)
        covered = chosen >= 0
        rows = chosen[covered]
        signs = np.einsum("ij,ij->i", inputs[covered] - self.anchors[rows], self.normals[rows]) >= 0
        predicted[covered] = self.classes[rows, signs.astype(np.int64)]
        return chosen, predicted
