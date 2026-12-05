"""Build with the project's Windows scripts, then publish the runnable files."""

import argparse
import msvcrt
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


PROJECT = Path(__file__).resolve().parents[1]
TOOLS = PROJECT / ".build-tools"
DIST = PROJECT / "dist-go"
OUTPUT = PROJECT / "output"
RELEASE_FILES = (
    "PopTrans.exe",
    "translate-ui.exe",
    "ai_engine.exe",
    "icon.ico",
    "models/rapidocr/ch_PP-OCRv4_det_infer.onnx",
    "models/rapidocr/ch_PP-OCRv4_rec_infer.onnx",
    "models/rapidocr/ch_ppocr_mobile_v2.0_cls_infer.onnx",
    "models/rapidocr/vi_PP-OCRv6_rec_infer.onnx",
    "models/rapidocr/vi_PP-OCRv6_rec_dict.txt",
    "models/rapidocr/VI-PP-OCRv6-LICENSE.txt",
    "models/rapidocr/korean_PP-OCRv5_rec_infer.onnx",
    "models/rapidocr/KO-PP-OCRv5-LICENSE.txt",
    "models/rapidocr/japan_PP-OCRv6_rec_small.onnx",
    "models/rapidocr/JA-PP-OCRv6-LICENSE.txt",
)
MODEL = "models/Hy-MT3-1.8B-GGUF/Hy-MT3-1.8B-Q4_K_M.gguf"
INTERMEDIATE_PATHS = (
    "build/bin",
    "build-ai",
    "dist-ai",
    "frontend/dist",
    "backend/__pycache__",
    "scripts/__pycache__",
    ".pyinstaller",
    "cmd/translate-go/translate-go-res.syso",
)


def publish_release():
    files = list(RELEASE_FILES)
    if not (OUTPUT / MODEL).exists() and (DIST / MODEL).is_file():
        files.append(MODEL)

    with TemporaryDirectory(prefix="release-", dir=TOOLS) as temp:
        staging = Path(temp)
        replacements = []
        for name in files:
            source = DIST / name
            target = OUTPUT / name
            pending = staging / "new" / name
            pending.parent.mkdir(parents=True, exist_ok=True)
            if name == MODEL:
                os.link(source, pending)
            else:
                shutil.copy2(source, pending)
            backup = None
            if target.exists():
                backup = staging / "previous" / name
                backup.parent.mkdir(parents=True, exist_ok=True)
                os.link(target, backup)
            replacements.append((pending, target, backup))

        published = []
        try:
            for pending, target, backup in replacements:
                target.parent.mkdir(parents=True, exist_ok=True)
                pending.replace(target)
                published.append((target, backup))
        except OSError:
            for target, backup in reversed(published):
                if backup is None:
                    target.unlink()
                else:
                    backup.replace(target)
            raise


def clean_intermediates():
    targets = []
    for name in INTERMEDIATE_PATHS:
        target = PROJECT / name
        resolved = target.resolve()
        if (
            not resolved.is_relative_to(PROJECT)
            or resolved != target
            or target.is_symlink()
            or target.is_junction()
        ):
            raise OSError(f"Redirected cleanup path: {target}")
        if target.exists():
            targets.append(target)

    if not targets:
        print("No intermediate build files to clean.")
        return

    for target in targets:
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
        print(f"Removed {target.relative_to(PROJECT)}")
    print("Build cleanup complete.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", action="store_true", help="remove intermediate build files")
    args = parser.parse_args()

    with (TOOLS / "build.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            print("Another local build or cleanup is running.", file=sys.stderr)
            return 1

        if args.clean:
            try:
                clean_intermediates()
            except OSError as error:
                print(f"Build cleanup failed. {error}", file=sys.stderr)
                return 1
            return 0

        build = subprocess.run(
            ["cmd.exe", "/d", "/c", "call", r"scripts\build_all.bat"], cwd=PROJECT
        )
        if build.returncode:
            return build.returncode
        try:
            publish_release()
        except PermissionError as error:
            print(f"Could not update {OUTPUT}. Close PopTrans and try again. {error}", file=sys.stderr)
            return 1
        except OSError as error:
            print(f"Could not publish {OUTPUT}. {error}", file=sys.stderr)
            return 1

    print(f"\nBuild ready: {OUTPUT / 'PopTrans.exe'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
