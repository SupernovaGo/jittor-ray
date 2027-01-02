"""Build in a temporary directory and check both artifacts without ML dependencies."""

from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        source = tmp / "source"
        source.mkdir()
        for name in ["pyproject.toml", "MANIFEST.in", "compatibility.json", "requirements.txt",
                     "README.md", "README.en.md", "AGENTS.md", "LICENSE"]:
            shutil.copy2(ROOT / name, source)
        for name in ["jittor_ray", "docs", "examples", "support", "tests", "tools", "upstream"]:
            shutil.copytree(ROOT / name, source / name, ignore=shutil.ignore_patterns("__pycache__"))
        subprocess.run([sys.executable, "-B", "-c",
                        "import setuptools.build_meta as b; b.build_sdist('dist'); b.build_wheel('dist')"],
                       cwd=source, stdout=subprocess.DEVNULL, check=True)
        with tarfile.open(next((source / "dist").glob("*.tar.gz"))) as archive:
            files = {m.name.split("/", 1)[1]: m for m in archive if m.isfile()}
            for obj in (source / "upstream").rglob("*"):
                if obj.is_file():
                    assert archive.extractfile(files[obj.relative_to(source).as_posix()]).read() == obj.read_bytes()
            assert {"LICENSE", "docs/support.md", "support/results.json", "examples/arguments.csv",
                    "tools/support_matrix.py", "tools/fashion_record.py", "tools/fashion_parity.py",
                    "tools/training/__main__.py", "tools/training/rl_record.py", "tools/training/rl_compare.py",
                    "docs/training.md", "docs/training.en.md", "compatibility.json"} <= files.keys()
        wheel = next((source / "dist").glob("*.whl"))
        with zipfile.ZipFile(wheel) as archive:
            files = archive.namelist()
            assert all(name.startswith("jittor_ray/") or ".dist-info/" in name for name in files)
            assert any(name.endswith("/LICENSE") for name in files)
            assert {"jittor_ray/_examples.py", "jittor_ray/commands.py"} <= set(files)
            assert {"jittor_ray/fashion.py", "jittor_ray/vision.py"} <= set(files)
            assert not any(name.endswith(("/fashion_record.py", "/fashion_parity.py")) for name in files)
        target = tmp / "site"
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps",
                        "--target", str(target), str(wheel)], cwd=tmp, check=True)
        subprocess.run([sys.executable, "-I", "-X", "utf8", "-c", """
import sys
from importlib.metadata import distribution
sys.path.insert(0, sys.argv[1])
ep = {entry.name: entry for entry in distribution("jittor-ray").entry_points}
assert ep["jittor_ray"].group == "jittor.module_patches"
assert ep["jittor_ray"].load().__name__ == "register"
sys.argv = ["jittor-ray", "find", "ax_example.py", "--device", "cpu"]
assert ep["jittor-ray"].load()() == 0
sys.argv = ["jittor-ray", "find", "torch_quick_start.py", "--device", "cuda"]
assert ep["jittor-ray"].load()() == 0
from jittor_ray.fashion import SOURCES
from jittor_ray.vision import select_vision, detection_ops
assert len(SOURCES) == 2
assert "tools.fashion_record" not in sys.modules and "tools.fashion_parity" not in sys.modules
assert not {"torch", "ray", "jittor"} & set(sys.modules)
""", str(target)], cwd=tmp, check=True)
        print("Checked wheel, isolated CLI, entry point and upstream sdist contents")


if __name__ == "__main__":
    main()
