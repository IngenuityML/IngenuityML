#!/usr/bin/env python3
"""Write the small bundled sklearn datasets as C++ double tables."""

import os

import numpy as np
from sklearn.datasets import (
    load_breast_cancer,
    load_diabetes,
    load_digits,
    load_iris,
    load_linnerud,
    load_wine,
)


def hex_float(value):
    return float(value).hex()


def emit_array(name, values, out):
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    out.write(f"const double {name}[] = {{\n")
    for index, value in enumerate(flat):
        out.write(hex_float(value))
        out.write(",\n" if index + 1 != len(flat) else "\n")
    out.write("};\n\n")


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, "src", "dataset_tables.cpp")
    loaders = {
        "iris": load_iris(return_X_y=True),
        "wine": load_wine(return_X_y=True),
        "breast_cancer": load_breast_cancer(return_X_y=True),
        "diabetes": load_diabetes(return_X_y=True),
        "digits": load_digits(return_X_y=True),
        "linnerud": load_linnerud(return_X_y=True),
    }
    with open(path, "w", encoding="utf-8") as out:
        out.write("#include \"ingenuityml/dataset_tables.hpp\"\n\n")
        out.write("namespace ingenuityml {\nnamespace datasets {\nnamespace tables {\n\n")
        for name, (features, target) in loaders.items():
            features = np.asarray(features, dtype=np.float64)
            target = np.asarray(target, dtype=np.float64)
            out.write(f"const int {name}_rows = {features.shape[0]};\n")
            out.write(f"const int {name}_cols = {features.shape[1]};\n")
            out.write(f"const int {name}_targets = {1 if target.ndim == 1 else target.shape[1]};\n")
            emit_array(f"{name}_data", features, out)
            emit_array(f"{name}_target", target, out)
        out.write("} // namespace tables\n} // namespace datasets\n} // namespace ingenuityml\n")
    print(path)


if __name__ == "__main__":
    main()
