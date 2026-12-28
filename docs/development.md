# 开发指南

使用稳定版 Rust，保留仓库的 Cargo.lock。在仓库根目录执行以下检查。

```sh
cargo fmt --all -- --check
cargo check --tests --locked
cargo test --locked
cargo clippy --all-targets --locked -- -D warnings
cargo build --release --locked
```

集成测试使用临时目录和本地回环 HTTP 服务，不需要真实密钥。架构测试使用 Rust 语法树检查生产代码的模块依赖。

## 持续集成

向 main 推送、提交针对 main 的 PR 或手动启动 CI，会检查格式、Clippy、文档和六个平台的编译、测试、安装。测试工具使用 Python 3 标准库，用户安装不需要 Python。

本机可按以下方式复现 Linux x86_64 的安装测试。请使用干净的构建输出目录 `dist/`，测试会修改其中的校验清单和测试二进制。

```sh
python3 scripts/tests/docs.py
python3 scripts/package.py release jingwei-linux-x86_64
python3 scripts/tests/install.py
```

在其他平台换用[对应文件名](usage.md)。Windows 分别用 `python scripts/tests/install.py powershell` 与 `python scripts/tests/install.py pwsh` 验证。测试使用独立的临时用户目录、模拟的模型服务和本地下载服务。

## 试构建

向 `feat/distribution` 推送会触发 Distribution。工作流进入默认分支后，可在 Actions 页面手动选择分支运行。手动运行只试构建，即使选择标签也不会发布。检查所有平台的测试结果，从汇总任务下载 `jingwei-distribution`，有效期 14 天。

## 正式发布

1. 在 main 上同步更新 Cargo.toml 和 Cargo.lock 的项目版本，确认 CI 与完整试构建通过。
2. 在已确认的提交上创建 `v主版本.次版本.补丁` 标签，单独推送该标签。工作流检查版本与提交归属。
3. 检查六份原生二进制、两份安装脚本、配置模板和 SHA256SUMS。工作流先建立草稿，附件完整后公开。
4. 从公开 Release 在干净环境验证安装、升级、配置和续聊。首次发布后将 README 的源码安装入口替换为下列命令，保留源码构建链接。

```sh
curl -fsSL https://github.com/unfallenwill/jingwei/releases/latest/download/install.sh | sh
```

```powershell
irm https://github.com/unfallenwill/jingwei/releases/latest/download/install.ps1 | iex
```

若上传中断，先核对草稿对应的标签与提交，清理该未发布草稿后重跑发布任务。已公开版本不得覆盖，修复后发布新版本。不要移动已发布标签。
