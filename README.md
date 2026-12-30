# 409 数据集管理器

用于斑马鱼鱼尾明场显微图像的桌面工具。可在同一窗口整理图片、调用 LabelMe 标注、检查质量、审核样本，并按鱼体分组导出 YOLO 和 COCO 训练集。

**开发环境**　macOS · Python 3.12 · uv · PySide6 · LabelMe · Pillow

**部署目标**　Windows 11 x64（Intel / AMD）

## 选择部署方式

| 你要做什么 | 从 GitHub 获取什么 | 如何更新 |
| --- | --- | --- |
| 在实验室电脑上双击运行，推荐 | [方式 A](#portable) · Releases 中的 `ZFTail_Win11_x64.zip` | 下载新版本，解压到另一个目录 |
| 跟随 Mac 上的代码更新，运行测试 | [方式 B](#source) · 通过 Git 克隆源码并用 uv 安装依赖 | `git pull --ff-only` 后执行 `uv sync --locked` |
| 在 Mac 上提交源码并提供 Windows 下载包 | [维护者步骤](#publish) · 检查、推送、构建和发布测试版 | 每次发布使用新标签，保留旧版供回退 |

两种部署方式都在本机运行。GitHub 只用于分发程序和共享配置。科研图片、实验标注、审核记录及导出结果要单独备份和迁移。建议把程序放在用户有写入权限的短路径中，把实验批次放在程序目录之外，例如 `D:\ZFTailData\batch_001`。

<a id="portable"></a>

## 方式 A · Windows 11 下载便携版

1. 登录有权限访问仓库的 GitHub 账号，进入仓库首页的 **Releases**。如果正在试用预发布版，请进入完整列表查看标有 **Pre-release** 的版本。
2. 展开目标版本的 **Assets**，下载 **`ZFTail_Win11_x64.zip`**。GitHub 自动生成的 `Source code (zip)` 仅含源码。若没有便携包，可先用方式 B，或请维护者按照下文上传。
3. 若发布说明提供了 SHA-256，可先在 PowerShell 中执行下方命令，将结果与发布说明核对。文件名或保存位置不同时调整路径。摘要不一致时先停止并重新下载。
4. 在资源管理器中右键压缩包，选择「全部解压」，例如解压到 `C:\Apps\ZFTail-rc1`。打开解压得到的 `ZFTail` 文件夹，双击 **`ZFTail.exe`**。保留同级的 `runtime`、`src`、`configs` 和其他文件。需要桌面图标时，为 EXE 创建快捷方式。
5. 出现「409数据集管理器」后，按下方[验收清单](#check)操作。便携包内置 Python 和依赖，无需先安装 Git、uv 或 PyCharm。

```powershell
Get-FileHash -Algorithm SHA256 "$HOME\Downloads\ZFTail_Win11_x64.zip"
```

**更新与回退**　关闭主程序及 LabelMe，备份自定义配置和数据。将新包解压到新目录，核对两份类别配置并用测试批次验收，再更换桌面快捷方式。保留旧版目录，必要时从旧目录启动。不要覆盖旧目录中的数据，也不要将便携包解压到 Git 克隆目录。

<a id="source"></a>

## 方式 B · Windows 11 通过 Git 和 uv 部署

### 1. 安装工具

首次安装需要联网。打开 PowerShell，已安装的工具可跳过。

```powershell
winget install --id Git.Git -e
winget install --id astral-sh.uv -e
```

安装后重新打开 PowerShell，检查两条命令均有版本号。若没有 `winget`，参阅 [Git for Windows](https://git-scm.com/install/windows) 和 [uv 安装文档](https://docs.astral.sh/uv/getting-started/installation/)。

```powershell
git --version
uv --version
```

### 2. 首次克隆并启动

在仓库页点击 **Code → HTTPS**，复制整个地址。下方命令逐行运行，有任何一步报错就暂停。私有仓库按 Git 的提示登录已获授权的 GitHub 账号。不要将密码或令牌写进地址。已有克隆时跳到「日常启动与更新」。

```powershell
Set-Location $HOME
$repo = Read-Host "粘贴 GitHub 仓库的 HTTPS 地址"
git clone $repo 409_Dataset_Manager
Set-Location "$HOME\409_Dataset_Manager"
git rev-parse --short HEAD
uv python install 3.12
uv sync --locked
uv run --locked python -m unittest discover -s tests -v
uv run --locked python -m zftail.main
```

确认提交号和 Mac 上准备部署的版本一致，测试末尾显示 `OK`，启动后出现主窗口。若 Mac 推送到非默认分支，先用 `git branch -r` 核实分支并用 `git switch 分支名` 切换。每台电脑由 uv 在本机创建 `.venv`，不要从 Mac 复制虚拟环境。

**源码版也可双击启动。** 完成同步后，若维护者另行提供了同版的 `ZFTail.exe`，将它单独放在仓库根目录，与 `pyproject.toml` 同级。启动器优先选择 `runtime\pythonw.exe`，缺少它才使用 `.venv\Scripts\pythonw.exe`。源码版应保持根目录没有 `runtime`。仅克隆仓库不会自动得到 EXE。

### 3. 日常启动与更新

日常启动只需执行以下命令。

```powershell
Set-Location "$HOME\409_Dataset_Manager"
uv run --locked python -m zftail.main
```

更新前关闭主程序及 LabelMe，检查工作区。若列出本地改动，先核对并备份，尤其是类别配置。未确认前不要重置或清理目录。

```powershell
Set-Location "$HOME\409_Dataset_Manager"
git status --short
```

工作区干净后逐行执行。任一步失败都先处理报错。

```powershell
git pull --ff-only
git rev-parse --short HEAD
uv sync --locked
uv run --locked python -m unittest discover -s tests -v
uv run --locked python -m zftail.main
```

<a id="check"></a>

## Windows 首次验收

先准备一份可写的测试批次。记录 Git 标签或提交号、电脑系统版本和测试结果。以下项目需在 Windows 11 实机确认。

- [ ] 主窗口标题正确，可打开带中文和空格的图片路径，预览与缩放正常。
- [ ] 「开始标注」只打开一个 LabelMe 窗口。保存后重新载入，核对同名 JSON 和多边形。
- [ ] 选两个含同名图片的不同目录，在 A 写审核状态和备注，切到 B 后重新检测，确认 B 不继承 A 的记录。重启后 A 的记录仍在。
- [ ] 统计页能区分缺失标注与负样本。分组划分后，同一鱼体未跨子集。
- [ ] 用同一份划分清单导出三种格式并检查完整性。真实科研数据和训练框架读取单独验收。

## 从原始图片到训练集

| 步骤 | 操作 | 核对要点 |
| --- | --- | --- |
| 1. 建立批次 | 导入 JPG、JPEG 或 PNG，也可使用「批量导入与整理」 | 整理会建立新批次，保留原文件。重命名后根据来源清单重新生成分组表 |
| 2. 标注 | 选中图片，点击「开始标注」，在 LabelMe 中绘制多边形 | 保存后核对 JSON 文件位置及 `imagePath`，避免同一张图片出现两份冲突标注 |
| 3. 质检与审核 | 检查图片、标注和类别配置，逐项处理警告与失败 | 自动检查和人工审核分别记录。修改标注后重新检测 |
| 4. 统计 | 查看数据集统计 | 核对类别分布、空标注、缺失标注及审核状态 |
| 5. 划分 | 按鱼体或实验批次分组，预览后执行 | 选择「按鱼体/实验批次分组」和「仅审核通过图片」。同一鱼体的相邻帧应放在同一子集，避免数据泄漏 |
| 6. 导出 | 在「训练集导出与验证」中复用同一份 `metadata/split_manifest.json` | YOLO 检测、YOLO 分割、COCO 分别使用独立输出目录 |
| 7. 复核 | 查看完整性报告，再用目标训练框架读取 | 核对各子集的图片数、目标数、类别和负样本数。结构验证与框架读取分别记录 |

当前版本面向单张显微图片的数据集构建。模型训练、细胞追踪和自动分割不在本程序内执行。

### 类别与负样本

[全局类别库](configs/category_library.json) 定义类别，[数据集映射](configs/labels.json) 管理标签别名和导出 ID。下面是默认映射。LabelMe 新标注建议使用完整类别名。

| 类别 | LabelMe 推荐名称 | YOLO ID | COCO ID |
| --- | --- | ---: | ---: |
| 血管 | `vessel` | 0 | 1 |
| 组织区域 | `tissue_region` | 1 | 2 |
| 红细胞 | `red_blood_cell` | 2 | 3 |
| 白细胞 | `white_blood_cell` | 3 | 4 |
| 血小板 | `platelet` | 4 | 5 |

兼容别名 `rbc`、`wbc`、`plt`。旧类别 `cell` 需要人工确认，不能自动归入具体血细胞类别。

**空标注与缺失标注要分开处理。** 逐张确认图片中没有当前任务要求的任何目标后，使用「生成负样本」创建含 `"shapes": []` 的同名 JSON。没有细胞但仍需标注血管或组织的图片应保留相应轮廓。缺少 JSON 的图片需要先核对，不能直接算作负样本。

### 建议的数据布局

可在仓库外建立独立数据目录，或使用仓库根目录下已被 Git 忽略的 `workspace_data/`。每个批次单独建目录。以下展示一个批次的示例，审核记录由程序生成。

```text
workspace_data/
└── batch_001/
    ├── image/
    │   ├── fish01_001.jpg
    │   └── fish02_001.jpg
    ├── annotations/
    │   └── labelme/
    │       ├── fish01_001.json
    │       └── fish02_001.json
    ├── metadata/
    │   └── review_records.json
    └── groups.csv
```

分组表使用 `image_name,group_id` 两列。图片名包含扩展名，同一鱼体的各张图片填写同一个分组 ID。也可以通过划分页面生成模板。

默认目标比例为训练集 70%、验证集 20%、测试集 10%，随机种子为 42。按组划分时，实际比例可有所偏离。

**审核记录按图片目录隔离。** 新批次的 `image/` 通常对应 `metadata/review_records.json`。同一父目录下新建的 `A/` 与 `B/` 各自使用 `metadata/reviews/A/review_records.json` 和 `metadata/reviews/B/review_records.json`。已有记录按归属兼容读取。迁移时保留图片目录名、对应标注和整个 `metadata/`，不要合并同名审核文件。

## 项目结构

| 路径 | 职责 |
| --- | --- |
| `src/zftail/main.py` | 创建 Qt 应用并启动主窗口 |
| `src/zftail/ui/` | 主窗口、图片整理、审核、统计、划分与导出页面 |
| `src/zftail/core/` | LabelMe JSON、YOLO TXT 解析及统一标注模型 |
| `src/zftail/services/` | 标注管理、质检、审核记录、批量整理、划分、导出与验证 |
| `configs/` | 全局类别库与默认数据集映射 |
| `tests/` | 单元测试和回归测试 |
| `docs/` | 可共享的操作及维护说明 |
| `tools/build_windows.py` | 构建 Windows x64 启动器和便携包 |
| `pyproject.toml`、`uv.lock` | 项目元数据、依赖声明及锁定版本 |

<a id="publish"></a>

## 维护者 · 在 Mac 上通过 GitHub 分发

### 1. 提交可复现的源码

已安装 Git 和 uv 可跳过安装。使用 Homebrew 时可运行 `brew install git uv`。在项目根目录检查当前状态。

```bash
git status -sb
git remote -v
```

仅当确认当前目录是项目根目录且尚未初始化 Git 时，才执行 `git init -b main`。如果没有 `origin`，先在 GitHub 创建空的私有仓库，勿自动生成 README、许可证或忽略文件。把下一行示例地址换成仓库页面复制的 HTTPS 地址。已有正确的 `origin` 就跳过。

```bash
git remote add origin https://github.com/YOUR_ACCOUNT/409_Dataset_Manager.git
```

确认 `.gitignore` 已排除 `__pycache__/`、`*.egg-info/`、`workspace_data/`、`.venv/`、`.idea/`、`dist/`、`build/`、`runtime/`、EXE 和发布压缩包。确认两份必要的类别配置允许提交。先测试，再暂存，每一步成功后再继续。

```bash
uv lock --check
uv run --locked python -m unittest discover -s tests -v
git add -A -- src/ tests/
git add -- README.md .gitignore pyproject.toml uv.lock tools/build_windows.py
git add -- configs/labels.json configs/category_library.json
git diff --cached --name-status
git diff --cached --check
git ls-files -- workspace_data/ .venv/ .idea/ dist/ build/ runtime/ '*.exe' '*.zip'
```

最后一条通常应无输出。另行检查并按需添加可共享的 `docs/` 文件和可选的 `zftail_windows.py`。检查 `git diff --cached`，确保暂存区及将推送的历史不包含科研数据、令牌或无关文件。确认后执行以下命令。若已提交且没有新改动，跳过提交命令。

```bash
git commit -m "Document Windows deployment and include the portable build script"
git push -u origin HEAD
git status -sb
git rev-parse --short HEAD
```

方式 B 的 Windows 电脑现在即可按相同分支克隆或拉取。只更新源码时可在此结束。

### 2. 构建 Windows 便携包

确认当前提交已推送，工作区干净。使用仓库中的 [构建脚本](tools/build_windows.py)，无需修改 Mac 开发环境。构建时需要联网获取 Windows x64 运行环境、锁定依赖和编译工具。脚本会更新 `dist/` 下的同名产物，旧包如需保留请提前另存。

```bash
uv run --no-project --python 3.12 --with ziglang==0.14.1 python tools/build_windows.py
unzip -tq dist/ZFTail_Win11_x64.zip
shasum -a 256 dist/ZFTail_Win11_x64.zip
open dist
```

确认本次构建成功后再使用输出。记录实际 Windows Python 版本、提交号和 ZIP 的 SHA-256。构建脚本会选择本机 uv 可下载的 Windows CPython 3.12.x，同一个补丁版本用于依赖安装。

| 文件 | 交付对象 |
| --- | --- |
| `dist/ZFTail_Win11_x64.zip` | 方式 A 的完整便携包，含启动器、Python、依赖、项目源码及配置 |
| `dist/ZFTail.exe` | 可选，供方式 B 已安装依赖的电脑放到仓库根目录。单独放在空目录中无法运行 |

### 3. 上传到 GitHub Releases

1. 在 GitHub 仓库打开 **Releases**，选择 **Draft a new release** 或首次发布入口。
2. 创建未使用的标签，例如 `v0.1.0-rc.1`。在 **Target** 选择本次构建对应的提交，核对提交号。下一次测试版使用新标签。
3. 上传 `dist/ZFTail_Win11_x64.zip` 至附件区。需要为源码版提供双击入口时，可额外上传 `dist/ZFTail.exe` 并写明依赖条件。不要用普通 Git 提交这些二进制产物。
4. 在说明里写明 Windows 11 x64、提交号、Windows Python 版本、压缩包 SHA-256、完整解压要求和待验收事项。检查附件未包含实验材料或凭据。
5. 真机验收前勾选 **Set as a pre-release**，确认后点击 **Publish release**。仅保存草稿不能作为普通用户的下载入口。私有仓库仍需访问权限。
6. 让 Windows 用户从 **Releases → Assets** 下载指定 ZIP，按方式 A 验收。新的 Git 提交不会自动更新已经上传或解压的便携包。

参考 [GitHub 发布管理](https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository) 和 [uv 的 Python 版本管理](https://docs.astral.sh/uv/concepts/python-versions/)。

## 版本控制与数据备份

- 一起提交 `pyproject.toml` 和 `uv.lock`。依赖变更由维护者在开发机更新锁文件并测试，部署机按锁文件安装。
- 检查忽略规则是否覆盖科研图片、实验目录、JSON、TXT、CSV、日志、模型权重和安装包。明确放行两份共享类别 JSON。新增必要配置或脱敏测试样例时，先检查内容，再在 `.gitignore` 中为具体路径添加例外。
- Git 只会忽略尚未跟踪的文件。用 `git ls-files -- workspace_data/` 检查数据目录，正常应无输出。若曾把科研数据或密钥提交到历史中，先暂停推送并处理历史记录。泄露的凭据应立即撤销或轮换。
- 图片、标注、审核记录和导出清单应单独备份。转移批次时保留相对目录结构，检查清单里的旧绝对路径，必要时在目标机重新划分和导出。

## 常见问题

| 现象 | 处理方法 |
| --- | --- |
| Releases 只有 Source code | 找到含便携 ZIP 的测试版。没有附件时用方式 B，或由维护者构建并上传 |
| 双击提示缺少源码或配置 | 先完整解压，确认 `ZFTail.exe` 与 `src`、`configs` 同级。便携版还应有 `runtime` |
| 双击闪退或 LabelMe 无法打开 | 在资源管理器地址栏输入 `%TEMP%`，查看 `ZFTail-start.log`。若无日志，在便携版根目录用下方命令查看报错 |
| Mac 打包提示找不到特定 Windows Python 补丁版本 | 检查构建脚本使用 `cpython-3.12-windows-x86_64-none`，运行 `uv python list --all-platforms --only-downloads 3.12`。仍无对应版本时按安装渠道更新 uv |
| GitHub 提示仓库不存在或无权限 | 核对 HTTPS 地址和私有仓库授权，确认登录正确账号。不要把访问令牌贴进命令或报错截图 |
| 找不到 `zftail` | 切换到仓库根目录，执行 `uv sync --locked`，使用 `uv run --locked python -m zftail.main` 启动 |
| 缺少锁文件或锁文件过期 | 核对分支与提交，确认 `pyproject.toml` 和 `uv.lock` 来自同一版本。由维护者检查后提交修复 |
| Windows 看不到 Mac 上的样本 | 实验数据独立保存，需另行复制完整批次并重新选择图片与标注路径 |
| 标注未被统计 | 确认标注格式、目录、同名文件和 JSON 中的图片引用，检查类别是否在当前映射内 |
| 文件没有被 Git 识别 | 使用 `git check-ignore -v -- 文件路径` 查看对应规则，确认是否确实需要共享 |

**便携版诊断**　在与 EXE 同级的文件夹里打开 PowerShell，分别检查 Python、LabelMe 命令入口与主窗口。最后一条会启动程序。分享报错前请遮盖个人路径和实验信息。

```powershell
.\runtime\python.exe --version
.\runtime\python.exe -m labelme --help
.\runtime\python.exe -X utf8 -m zftail.main
```
