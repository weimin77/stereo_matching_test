# technical-research-report 安装说明

发行包版本：1.0.0。此版本号用于标识本次分发包，不改变 Skill 的既有业务逻辑。

## 安装前检查

- 需要支持 Agent Skills 的 VS Code 与 GitHub Copilot，以及 Python 3.9 或更新版本。
- 安装器仅复制文件，不安装依赖、不修改 VS Code 设置，也不会覆盖已有同名 Skill。
- 如收到独立的 `.sha256` 文件，可在 Linux/WSL 中对下载的 ZIP 运行 `sha256sum -c <校验文件>`；Windows 可用 `Get-FileHash <ZIP路径> -Algorithm SHA256`，并与可信渠道提供的校验值比较。校验值只能验证内容一致性，不能单独证明发布者身份。

## 安装

解压整个 ZIP，在解压后的 `technical-research-report-1.0.0` 目录中运行：

```bash
python3 install.py
```

Windows PowerShell 可使用 `py -3 install.py`；若没有 Python Launcher，可改用 `python install.py`。安装器检查包内 `SHA256SUMS`，然后复制到当前用户的 `~/.copilot/skills/technical-research-report/`。Windows 原生和 WSL 分别使用各自用户目录；如需两者共用一份文件，参考安装后 Skill 的 README。

如果目标目录已存在，安装器会退出。请先自行备份或移走原目录，再重新运行；不要直接覆盖同事自行修改过的内容。可用 `--skills-dir <目录>` 安装到另一个 Skill 根目录，调用时无需管理员权限。

## 依赖和验证

切换到安装后的 Skill 目录，为当前环境安装依赖并检查：

```bash
python3 -m pip install python-docx pypandoc-binary pymupdf
python3 scripts/check_environment.py
python3 -m unittest discover -s tests -v
```

Windows PowerShell 使用 `py -3` 替代上述 `python3`。安装依赖可能需要网络和相应权限，建议使用虚拟环境；PDF 导出另需可用的 LibreOffice，或 Windows Word 与 PowerShell。Linux 下应安装可用中文字体；字体和渲染器会影响分页。环境检测和测试不自动安装系统软件。

在 VS Code 中打开新聊天，查找并调用 `/technical-research-report`，例如：`/technical-research-report 调研嵌入式视觉平台选型，输出 Markdown、DOCX 和 PDF`。具体生成参数、Windows/WSL 共用目录方法和限制见安装后的 `README.md`。

本包在 WSL Ubuntu 24.04 与 Windows Word 导出路径上验证；Windows 原生 VS Code 和 LibreOffice 的端到端渲染尚未验证。技术资料真实性、最终排版和字体替代仍需人工审核。