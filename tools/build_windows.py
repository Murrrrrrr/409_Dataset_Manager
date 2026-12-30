import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"

PYTHON = "cpython-3.12-windows-x86_64-none"

LAUNCHER = r"""
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <wchar.h>

static int error_box(const wchar_t *msg) {
    MessageBoxW(NULL, msg, L"ZFTail Studio", MB_OK | MB_ICONERROR);
    return 1;
}

static int exists(const wchar_t *name) {
    DWORD a = GetFileAttributesW(name);
    return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY);
}

int WINAPI wWinMain(HINSTANCE h, HINSTANCE prev, PWSTR args, int show) {
    wchar_t dir[32768], path[32768];
    DWORD n = GetModuleFileNameW(NULL, dir, 32768);

    if (!n || n >= 32768)
        return error_box(L"无法定位启动器。");

    wchar_t *slash = wcsrchr(dir, L'\\');

    if (!slash)
        return error_box(L"启动器路径无效。");

    slash[1] = 0;

    if (!SetCurrentDirectoryW(dir))
        return error_box(L"无法进入程序目录。");

    if (!exists(L"src\\zftail\\main.py") ||
        !exists(L"configs\\labels.json") ||
        !exists(L"configs\\category_library.json"))
        return error_box(L"缺少源码或配置，请完整解压后再启动。");

    const wchar_t *py = L"runtime\\pythonw.exe";

    if (!exists(py))
        py = L".venv\\Scripts\\pythonw.exe";

    n = GetFullPathNameW(py, 32768, path, NULL);

    if (!n || n >= 32768 || !exists(path))
        return error_box(
            L"缺少运行环境。请完整解压便携包，"
            L"或在源码目录执行 uv sync --locked。"
        );

    SetEnvironmentVariableW(L"PYTHONHOME", NULL);
    SetEnvironmentVariableW(L"PYTHONPATH", NULL);
    SetEnvironmentVariableW(L"PYTHONNOUSERSITE", L"1");

    wchar_t cmd[] =
        L"pythonw.exe -I -B -X utf8 -c \"import sys,os,tempfile;"
        L"sys.stderr=sys.stdout=open(os.path.join(tempfile.gettempdir(),"
        L"'ZFTail-start.log'),'a',encoding='utf-8',buffering=1);"
        L"sys.path.insert(0,os.path.abspath('src'));"
        L"from zftail.main import main;sys.exit(main())\"";

    STARTUPINFOW si = {0};
    PROCESS_INFORMATION pi = {0};

    si.cb = sizeof(si);

    if (!CreateProcessW(
        path,
        cmd,
        NULL,
        NULL,
        FALSE,
        0,
        NULL,
        dir,
        &si,
        &pi
    ))
        return error_box(
            L"无法启动 Python，请检查运行环境及文件权限。"
        );

    CloseHandle(pi.hThread);

    WaitForSingleObject(pi.hProcess, INFINITE);

    DWORD code = 1;

    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hProcess);

    if (code)
        return error_box(
            L"程序异常退出。请检查 %TEMP%\\ZFTail-start.log。"
        );

    return 0;
}
"""


def run(*args):
    subprocess.run(
        args,
        cwd=ROOT,
        check=True
    )


def build(tmp):
    app = tmp / "ZFTail"
    app.mkdir()

    # 生成 Windows 原生启动器源码
    c = tmp / "launcher.c"

    c.write_text(
        LAUNCHER,
        encoding="utf-8"
    )

    exe = app / "ZFTail.exe"

    # 编译 Windows x64 图形界面启动器
    run(
        sys.executable,
        "-m",
        "ziglang",
        "cc",
        "-target",
        "x86_64-windows-gnu",
        "-municode",
        "-Wl,--subsystem,windows",
        "-Os",
        "-s",
        c,
        "-luser32",
        "-o",
        exe
    )

    # 从 uv.lock 导出锁定的依赖
    req = tmp / "requirements.txt"

    run(
        "uv",
        "export",
        "--locked",
        "--no-emit-project",
        "--no-header",
        "--no-annotate",
        "--output-file",
        req,
        "--quiet"
    )

    # 自动下载当前 uv 支持的 Windows Python 3.12
    run(
        "uv",
        "python",
        "install",
        "--install-dir",
        tmp / "python",
        "--no-bin",
        "--no-registry",
        PYTHON
    )

    # 自动查找实际安装的 Windows Python 目录
    installs = [
        p
        for p in (tmp / "python").glob(
            "cpython-3.12.*-windows-x86_64-none"
        )
        if (p / "pythonw.exe").is_file()
        and (p / "python312.dll").is_file()
    ]

    if len(installs) != 1:
        raise RuntimeError(
            "无法唯一确定 Windows x64 Python 3.12 安装目录。"
        )

    source = installs[0]

    # 获取实际安装的 Python 版本号
    version = source.name.split("-")[1]

    print(
        f"Windows x64 运行环境为 Python {version}",
        flush=True
    )

    # 创建便携式 Python 运行环境
    runtime = app / "runtime"

    shutil.copytree(
        source,
        runtime,
        ignore=shutil.ignore_patterns(
            "python",
            "site-packages",
            "__pycache__",
            "*.pyc"
        )
    )

    site = runtime / "Lib" / "site-packages"

    # 安装与实际 Python 版本匹配的 Windows 依赖
    run(
        "uv",
        "pip",
        "install",
        "--require-hashes",
        "--only-binary",
        ":all:",
        "--no-deps",
        "--target",
        site,
        "--python-version",
        version,
        "--python-platform",
        "windows",
        "-r",
        req
    )

    # 复制 Windows 运行库
    for dll in (site / "PySide6").glob("*140*.dll"):
        shutil.copy2(
            dll,
            runtime / dll.name
        )

    # 配置便携式 Python 模块搜索路径
    (runtime / "python312._pth").write_text(
        ".\n"
        "DLLs\n"
        "Lib\n"
        "Lib\\site-packages\n"
        "..\\src\n"
        "import site\n",
        encoding="ascii"
    )

    # 复制项目 Python 源码
    for src in (ROOT / "src/zftail").rglob("*.py"):
        if src.is_symlink():
            raise ValueError(src)

        target = app / src.relative_to(ROOT)

        target.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        shutil.copy2(
            src,
            target
        )

    # 复制必要配置文件
    (app / "configs").mkdir()

    for name in (
        "configs/labels.json",
        "configs/category_library.json",
        "pyproject.toml",
        "uv.lock"
    ):
        shutil.copy2(
            ROOT / name,
            app / name
        )

    # 生成 Windows 便携版压缩包
    archive = tmp / "ZFTail_Win11_x64.zip"

    with ZipFile(
        archive,
        "w",
        ZIP_DEFLATED,
        compresslevel=5
    ) as out:

        for f in sorted(app.rglob("*")):

            if (
                f.is_file()
                and site / "bin" not in f.parents
                and f.name != ".lock"
            ):
                out.write(
                    f,
                    f.relative_to(tmp)
                )

    # 输出最终构建结果
    DIST.mkdir(exist_ok=True)

    for f in (exe, archive):
        f.replace(DIST / f.name)
        print(DIST / f.name)


if __name__ == "__main__":

    with TemporaryDirectory(dir=ROOT) as folder:
        build(Path(folder))