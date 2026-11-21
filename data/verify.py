"""Verify downloaded TSPLIB bytes, coordinates, and official optimal tours."""

import gzip
import hashlib
import json
import math
from pathlib import Path


def verify():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "data/manifest.json").read_text(encoding="utf-8"))
    results = []
    for instance in manifest["instances"]:
        for entry in instance["files"].values():
            content = (root / entry["path"]).read_bytes()
            archive = (root / entry["archive"]["path"]).read_bytes()
            if hashlib.sha256(content).hexdigest() != entry["sha256"]:
                raise ValueError(f"SHA256 mismatch: {entry['path']}")
            if hashlib.sha256(archive).hexdigest() != entry["archive"]["sha256"]:
                raise ValueError(f"Archive SHA256 mismatch: {entry['path']}")
            if gzip.decompress(archive) != content:
                raise ValueError(f"Decompression mismatch: {entry['path']}")
        coord_text = (root / instance["files"]["coordinates"]["path"]).read_text(encoding="ascii")
        coords = {}
        for line in coord_text.split("NODE_COORD_SECTION", 1)[1].splitlines():
            fields = line.split()
            if not fields or fields[0] == "EOF":
                continue
            coords[int(fields[0])] = (float(fields[1]), float(fields[2]))
        tour_text = (root / instance["files"]["optimal_tour"]["path"]).read_text(encoding="ascii")
        tour = []
        for token in tour_text.split("TOUR_SECTION", 1)[1].split():
            if token in ("-1", "EOF"):
                break
            tour.append(int(token))
        n = instance["dimension"]
        if len(coords) != n or len(tour) != n or set(tour) != set(range(1, n + 1)):
            raise ValueError(f"Invalid coordinates or Hamiltonian tour: {instance['name']}")
        length = sum(
            math.floor(math.dist(coords[a], coords[b]) + 0.5)
            for a, b in zip(tour, tour[1:] + tour[:1])
        )
        if length != instance["optimum"]:
            raise ValueError(f"Length mismatch: {instance['name']}: {length}")
        results.append({"instance": instance["name"], "nodes": n, "verified_optimum": length})
    return results


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
