"""ZFTail Studio 14 · Mac 打包和 Windows 部署自检。"""
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
import tomllib
import unittest
import zipfile
from datetime import datetime
from importlib.metadata import version
from pathlib import Path, PureWindowsPath

ROOT = Path.cwd()
NAME = "zftail_windows.py"
REQUIRED = [
    "pyproject.toml", "uv.lock", "configs/labels.json",
    "configs/category_library.json", "src/zftail/main.py",
    "src/zftail/services/batch_editor.py",
    "src/zftail/services/negative_samples.py",
    "src/zftail/services/dataset_integrity_checker.py",
    "tests/test_batch_editor.py", "tests/test_negative_samples.py",
] + [
    f"src/zftail/ui/{s}.py" for s in (
        "main_window", "main_window_base", "statistics_page", "review_page",
        "dataset_split_page", "coco_export_page", "training_export_page",
        "negative_samples",
    )
]


def command(mode):
    action = ("zftail_windows.py check" if mode == "check"
              else "-m zftail.main")
    lines = [
        "@echo off", "setlocal EnableExtensions DisableDelayedExpansion",
        'pushd "%~dp0" || exit /b 1', "set PYTHONUTF8=1",
        "where uv.exe >nul 2>&1",
        "if errorlevel 1 (",
        "  echo Install uv first: winget install --id=astral-sh.uv -e",
        "  goto fail", ")",
        f"uv.exe run --locked --python 3.12 python -X utf8 {action}",
        "if errorlevel 1 goto fail", "popd",
    ]
    if mode == "check":
        lines.extend(["echo Checks passed. Open 02_Start.cmd next.", "pause"])
    lines.extend(["exit /b 0", ":fail", "echo Failed. See the error above.",
                  "popd", "pause", "exit /b 1"])
    return ("\r\n".join(lines) + "\r\n").encode("ascii")


def pack():
    missing = [p for p in REQUIRED if not (ROOT / p).is_file()]
    if missing:
        raise SystemExit("请在完整项目根目录执行，缺少：\n" + "\n".join(missing))
    subprocess.run(["uv", "lock", "--check"], check=True)
    for name in REQUIRED[2:4]:
        json.loads(Path(name).read_text(encoding="utf-8-sig"))
    files = set(REQUIRED)
    for folder in ("src/zftail", "tests"):
        for p in Path(folder).rglob("*.py"):
            if all(not x.startswith(".") and x != "__pycache__" for x in p.parts):
                files.add(p.as_posix())
    payload = {NAME: Path(__file__).read_bytes(),
               "01_Check.cmd": command("check"), "02_Start.cmd": command("start")}
    seen = set()
    for name in sorted(files):
        p = Path(name)
        if p.resolve() != ROOT / p or not p.is_file():
            raise SystemExit(f"请检查链接或异常路径：{p}")
        if name.casefold() in seen or any(
            PureWindowsPath(x).is_reserved() or x.endswith((" ", "."))
            or any(c in '<>:"\\|?*' or ord(c) < 32 for c in x) for x in p.parts
        ):
            raise SystemExit(f"Windows 文件名冲突或不可用：{name}")
        seen.add(name.casefold())
        data = p.read_bytes()
        if p.suffix == ".py":
            compile(data, name, "exec")
        payload[name] = data
    hashes = {k: hashlib.sha256(v).hexdigest() for k, v in payload.items()}
    payload["SHA256.json"] = json.dumps(hashes, indent=2).encode()
    out = ROOT / datetime.now().strftime("ZFTail_Win11_%Y%m%d_%H%M%S_%f.zip")
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        z = Path(tmp) / "build.zip"
        with zipfile.ZipFile(z, "x", zipfile.ZIP_DEFLATED) as archive:
            for name, data in payload.items():
                archive.writestr("409_Dataset_Manager/" + name, data)
        with zipfile.ZipFile(z) as archive:
            if archive.testzip() is not None:
                raise RuntimeError("压缩包校验失败")
        if out.exists():
            raise FileExistsError(out)
        z.rename(out)
    print("已生成", out)
    print("文件数", len(payload), "不含 .venv、workspace_data 和科研图片。")


def check():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    log = ROOT / f"check_{stamp}.txt"
    print("Log:", log, flush=True)
    with log.open("x", encoding="utf-8") as f:
        def note(msg):
            print(msg, flush=True)
            print(msg, file=f, flush=True)

        try:
            note(platform.platform() + " / Python " + platform.python_version())
            note(subprocess.check_output(["uv", "--version"], text=True).strip())
            if sys.version_info[:2] != (3, 12):
                raise RuntimeError("需要 Python 3.12")
            sums = json.loads(Path("SHA256.json").read_text(encoding="utf-8"))
            for name, expected in sums.items():
                if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
                    raise ValueError(f"解压后文件已改变：{name}")
            note(f"Files verified: {len(sums)}")
            project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
            note("ZFTail " + project["project"]["version"])
            for pkg in ("PySide6", "Pillow", "labelme"):
                note(pkg + " " + version(pkg))
            with tempfile.TemporaryDirectory(dir=ROOT, prefix="鱼尾 测试 ") as tmp:
                p = Path(tmp) / "样本 01.json"
                p.write_text('{"shapes":[]}', encoding="utf-8")
                if json.loads(p.read_text(encoding="utf-8")) != {"shapes": []}:
                    raise RuntimeError("中文路径读写失败")
            note("UTF-8 path OK")
            for args in (["-m", "labelme", "--help"], [NAME, "window"]):
                subprocess.run([sys.executable, "-X", "utf8", *args],
                               stdout=f, stderr=f, check=True, timeout=120)
                note("OK " + " ".join(args))
            suite = unittest.defaultTestLoader.discover("tests")
            result = unittest.TextTestRunner(stream=f, verbosity=2).run(suite)
            note(f"Tests {result.testsRun}, skipped {len(result.skipped)}")
            if not result.testsRun or not result.wasSuccessful():
                raise RuntimeError("请查看测试日志")
            note("AUTOMATED CHECKS PASSED. Manual acceptance pending.")
        except Exception:
            import traceback
            traceback.print_exc(file=f)
            raise


def window():
    from PySide6.QtWidgets import QApplication
    from zftail.ui.main_window import MainWindow
    app = QApplication([])
    w = MainWindow()
    w.show()
    app.processEvents()
    if not w.isVisible() or not hasattr(w, "organize"):
        raise RuntimeError("主窗口未正常初始化")
    w.close()


if __name__ == "__main__":
    if sys.argv[1:] == ["window"]:
        window()
    elif sys.argv[1:] == ["check"]:
        check()
    elif not sys.argv[1:]:
        pack()
    else:
        raise SystemExit("用法：python zftail_windows.py [check|window]")