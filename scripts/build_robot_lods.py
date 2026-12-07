#!/usr/bin/env python3
"""Build and verify the browser-only Unitree G1 mesh pack."""

import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "web" / "assets"
SOURCE = ROOT / "scripts" / "simplify_lods.cpp"
EXECUTABLE = Path("/tmp/simplify_lods")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def stl_bounds(path):
    data = path.read_bytes()
    count = struct.unpack_from("<I", data, 80)[0]
    require(len(data) == 84 + 50 * count and count > 0, f"{path.name}: invalid STL size")
    lo = [math.inf] * 3
    hi = [-math.inf] * 3
    for row in struct.iter_unpack("<12fH", memoryview(data)[84:]):
        for axis in range(3):
            a, b, c = row[3 + axis], row[6 + axis], row[9 + axis]
            lo[axis] = min(lo[axis], a, b, c)
            hi[axis] = max(hi[axis], a, b, c)
    return count, lo + hi


def verify(bin_path, manifest_path, meshes):
    data = memoryview(bin_path.read_bytes())
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    require(manifest["version"] == 1, "invalid pack version")
    require(len(meshes) == 49 and list(manifest["meshes"]) == [p.name for p in meshes],
            "manifest must include all 49 STLs in filename order")
    require(0 < len(data) < 4_000_000, "binary pack size must be below 4 MB")

    cursor = original = render = shadow = 0
    max_deviation = 0.0
    for path in meshes:
        name = path.name
        entry = manifest["meshes"][name]

        def chunk(field, size):
            nonlocal cursor
            start = entry[field + "Off"]
            end = start + size
            padded = (end + 3) & ~3
            require(start % 4 == 0 and start == cursor and padded <= len(data),
                    f"{name}: invalid {field} chunk")
            require(not any(data[end:padded]), f"{name}: nonzero {field} padding")
            cursor = padded
            return data[start:end]

        count, bounds = stl_bounds(path)
        require(count == entry["origTris"], f"{name}: incorrect original triangle count")
        original += count
        lod_counts = []
        for lod in ("render", "shadow"):
            verts, indices = entry[lod + "VertCount"], entry[lod + "IdxCount"]
            require(0 < verts <= 65535 and 0 < indices <= count * 3 and indices % 3 == 0,
                    f"{name}: invalid {lod} counts")
            lod_counts.append(indices // 3)
            pos = list(struct.iter_unpack("<3f", chunk(lod + "Pos", verts * 12)))
            require(all(math.isfinite(v) for point in pos for v in point), f"{name}: nonfinite {lod} position")
            if lod == "render":
                axes = list(zip(*pos))
                packed_bounds = [min(axis) for axis in axes] + [max(axis) for axis in axes]
                deviation = max(abs(a - b) for a, b in zip(packed_bounds, bounds))
                require(deviation < 0.002, f"{name}: render bounds deviate {deviation * 1000:.3f} mm")
                max_deviation = max(max_deviation, deviation)
                normals = struct.iter_unpack("<3f", chunk("renderNorm", verts * 12))
                require(all(abs(x*x + y*y + z*z - 1) < 1e-5 for x, y, z in normals),
                        f"{name}: nonfinite or nonunit normal")
            triangles = struct.iter_unpack("<3H", chunk(lod + "Idx", indices * 2))
            for a, b, c in triangles:
                if max(a, b, c) >= verts:
                    raise ValueError(f"{name}: out-of-bounds {lod} index")
                ax, ay, az = pos[a]
                bx, by, bz = pos[b]
                cx, cy, cz = pos[c]
                ux, uy, uz = bx - ax, by - ay, bz - az
                vx, vy, vz = cx - ax, cy - ay, cz - az
                if uy*vz == uz*vy and uz*vx == ux*vz and ux*vy == uy*vx:
                    raise ValueError(f"{name}: zero-area {lod} triangle")
        require(lod_counts[1] <= lod_counts[0], f"{name}: shadow exceeds render triangle count")
        render += lod_counts[0]
        shadow += lod_counts[1]

    require(cursor == len(data), "binary pack contains trailing data")
    require(render == manifest["totalRenderTris"] and 85_000 <= render <= 95_000, "invalid render total")
    require(shadow == manifest["totalShadowTris"] and 14_000 <= shadow <= 18_000, "invalid shadow total")
    return original, render, shadow, max_deviation * 1000, len(data)


def main():
    mesh_dir = ASSETS / "meshes"
    meshes = sorted(mesh_dir.glob("*.STL"))
    with tempfile.TemporaryDirectory(prefix="robot-lods-", dir="/tmp") as tmp:
        work = Path(tmp)
        if not os.access(EXECUTABLE, os.X_OK) or EXECUTABLE.stat().st_mtime_ns < SOURCE.stat().st_mtime_ns:
            exe = work / "simplify_lods"
            subprocess.run(["clang++", "-O3", "-std=c++17", str(SOURCE), "-o", str(exe)], check=True)
            os.replace(exe, EXECUTABLE)
        binary = work / "robot_lods.bin"
        manifest = work / "robot_lods.json"
        subprocess.run([str(EXECUTABLE), str(mesh_dir), str(binary), str(manifest)], check=True)
        original, render, shadow, deviation, size = verify(binary, manifest, meshes)
        os.replace(binary, ASSETS / binary.name)
        os.replace(manifest, ASSETS / manifest.name)

    print(f"{'Metric':<22} {'Value':>15}")
    print(f"{'Original triangles':<22} {original:>15,}")
    print(f"{'Render triangles':<22} {render:>15,}")
    print(f"{'Shadow triangles':<22} {shadow:>15,}")
    print(f"{'Max bounds deviation':<22} {deviation:>12.4f} mm")
    print(f"{'Binary pack size':<22} {size:>9,} bytes")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError, struct.error) as error:
        sys.exit(f"build_robot_lods: {error}")
