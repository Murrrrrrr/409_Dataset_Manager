# ZFTail Studio · 409 数据集管理器

用于斑马鱼鱼尾明场显微图像的桌面数据集管理工具。研究人员可以在同一个窗口管理图片、调用 LabelMe 标注、检查标注质量、审核样本，并将按鱼体分组的数据导出为 YOLO 或 COCO 训练集。

**运行环境**　Python 3.12 · PySide6 · LabelMe · Pillow · uv

**开发平台**　macOS　｜　**目标平台**　Windows 11 x64，真机验收中

GitHub 管理源码、类别配置和依赖版本。每台电脑在本地运行桌面程序，实验数据单独存放。克隆仓库不会下载科研图片、历史标注或审核记录。

## 快速开始

### 1. 安装 Git 和 uv

首次安装需要联网。已安装的工具可以跳过。安装后重新打开终端，用 `git --version` 和 `uv --version` 确认命令可用。

**Windows 11 · PowerShell**

```powershell
winget install --id Git.Git -e
winget install --id astral-sh.uv -e
```

**macOS · 已安装 Homebrew 的终端**

```bash
brew install git uv
```

其他安装方式见 [Git 下载页](https://git-scm.com/downloads) 和 [uv 安装文档](https://docs.astral.sh/uv/getting-started/installation/)。

### 2. 克隆并启动

在 GitHub 仓库页面点击 **Code → HTTPS**，复制地址，替换下方示例 URL。私有仓库需要使用有访问权限的账号登录。请在准备存放项目的父目录执行命令。已有本地项目时直接进入项目根目录，跳过克隆。

```bash
git clone https://github.com/YOUR_ACCOUNT/409_Dataset_Manager.git 409_Dataset_Manager
cd 409_Dataset_Manager
uv python install 3.12
uv sync --locked
uv run --locked python -m zftail.main
```

出现「409数据集管理器」主窗口后，选择一个图片文件夹开始使用。首次运行会创建本机的 `.venv`。不要从另一台电脑复制虚拟环境。

### 3. 日常启动与更新

日常启动只需在包含 `pyproject.toml` 的项目根目录执行以下命令。

```bash
uv run --locked python -m zftail.main
```

更新前关闭主窗口和 LabelMe。运行 `git status --short`，如果列出本地改动，先检查并保存。确认工作区干净后再更新。

```bash
git pull --ff-only
uv sync --locked
uv run --locked python -m unittest discover -s tests -v
uv run --locked python -m zftail.main
```

如果拉取、依赖同步或测试失败，先处理报错再启动。记录 `git rev-parse --short HEAD` 的结果，便于确认两台电脑使用同一版代码。

## 从原始图片到训练集

| 步骤 | 操作 | 核对要点 |
| --- | --- | --- |
| 1. 建立批次 | 导入 JPG、JPEG 或 PNG，也可使用「批量导入与整理」 | 整理会建立新批次，保留原文件。重命名后根据来源清单重新生成分组表 |
| 2. 标注 | 选中图片，点击「开始标注」，在 LabelMe 中绘制多边形 | 保存后核对 JSON 文件位置及 `imagePath`，避免同一张图片出现两份冲突标注 |
| 3. 质检与审核 | 检查图片、标注和类别配置，逐项处理警告与失败 | 自动检查和人工审核分别记录。修改标注后重新检测 |
| 4. 统计 | 查看数据集统计 | 核对类别分布、空标注、缺失标注及审核状态 |
| 5. 划分 | 按鱼体或实验批次分组，预览后执行 | 建议仅使用审核通过的样本。同一鱼体的相邻帧应放在同一子集，避免数据泄漏 |
| 6. 导出 | 在「训练集导出与验证」中选择 `metadata/split_manifest.json` | YOLO 检测、YOLO 分割、COCO 分别使用独立输出目录 |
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

## 项目结构

| 路径 | 职责 |
| --- | --- |
| `src/zftail/main.py` | 创建 Qt 应用并启动主窗口 |
| `src/zftail/ui/` | 主窗口、图片整理、审核、统计、划分与导出页面 |
| `src/zftail/core/` | LabelMe JSON、YOLO TXT 解析及统一标注模型 |
| `src/zftail/services/` | 标注管理、质检、审核记录、批量整理、划分、导出与验证 |
| `configs/` | 全局类别库与默认数据集映射 |
| `tests/` | 单元测试和回归测试 |
| `docs/` | 标注规范、批次记录与导出说明 |
| `pyproject.toml`、`uv.lock` | 项目元数据、依赖声明及锁定版本 |

## 从 Mac 首次发布到 GitHub

此节供维护者使用。仅安装软件的同事可直接使用上面的快速开始。

1. 建议先创建 **Private** 空仓库，不勾选自动添加 README、.gitignore 或许可证。准备好仓库的 HTTPS 地址。
2. 在 Mac 项目根目录确认 `README.md`、`.gitignore` 和 `uv.lock` 就位。已有 Git 仓库先查看 `git status`、`git remote -v` 和提交历史。下方示例假定新仓库使用 `main` 分支。
3. 运行以下检查。仅在尚未初始化 Git 时执行 `git init -b main`。

```bash
uv lock --check
uv run --locked python -m unittest discover -s tests -v
git init -b main
git add README.md .gitignore pyproject.toml uv.lock src/ tests/ configs/labels.json configs/category_library.json
git status --short
git diff --cached --stat
git diff --cached --check
```

如有需要，单独检查并添加可公开的 `docs/` 文档和可选的 `zftail_windows.py`。检查 `git diff --cached` 及 `git ls-files`，确保没有实验材料、个人路径、访问令牌或私有凭据。确认无误后提交，再将下面的 URL 换成实际仓库地址。已有 `origin` 时先核对地址，跳过添加远程仓库的命令。

```bash
git commit -m "Initial import of ZFTail Studio"
git remote add origin https://github.com/YOUR_ACCOUNT/409_Dataset_Manager.git
git remote -v
git push -u origin main
```

以后在 Mac 上修改代码，测试后按文件提交并 `git push`。Windows 端按「日常启动与更新」同步。通过 Git 克隆运行时无需生成或传输 Windows 压缩包。

### 版本控制与数据备份

- 一起提交 `pyproject.toml` 和 `uv.lock`。依赖变更由维护者在开发机更新锁文件并测试，部署机按锁文件安装。
- 默认忽略科研图片、实验目录、JSON、TXT、CSV、日志、模型权重和安装包。两份共享类别 JSON 已明确放行。新增必要配置或脱敏测试样例时，先检查内容，再在 `.gitignore` 中为具体路径添加例外。
- Git 只会忽略尚未跟踪的文件。用 `git ls-files -- workspace_data/` 检查数据目录，正常应无输出。若曾把科研数据或密钥提交到历史中，先暂停推送并处理历史记录。泄露的凭据应立即撤销或轮换。
- 图片、标注、审核记录和导出清单应单独备份。转移批次时保留相对目录结构，检查清单里的旧绝对路径，必要时在目标机重新划分和导出。

## 常见问题

| 现象 | 处理方法 |
| --- | --- |
| 找不到 `zftail.ui.main_window_base` | 确认 `src/zftail/ui/main_window_base.py` 和 `main_window.py` 均已提交且版本匹配。不要把新窗口复制成基础窗口 |
| 找不到 `zftail` | 切换到仓库根目录，执行 `uv sync --locked`，使用 `uv run --locked python -m zftail.main` 启动 |
| 缺少锁文件或锁文件过期 | 核对分支与提交，确认 `pyproject.toml` 和 `uv.lock` 来自同一版本。由维护者检查后提交修复 |
| Windows 看不到 Mac 上的样本 | 实验数据独立保存，需另行复制完整批次并重新选择图片与标注路径 |
| 标注未被统计 | 确认标注格式、目录、同名文件和 JSON 中的图片引用，检查类别是否在当前映射内 |
| 文件没有被 Git 识别 | 使用 `git check-ignore -v -- 文件路径` 查看对应规则，确认是否确实需要共享 |
