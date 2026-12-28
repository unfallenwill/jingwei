# Jingwei · 精卫

一个极简的终端 Coding Agent。在项目目录里提问、查找实现、修改代码，随时按 **Ctrl+O** 查看执行过程。

Jingwei 只使用 **Glob、Grep、Read、Edit** 四个文件工具。它可以直接修改工作区文件，没有 Shell 执行能力。构建和测试由你或 CI 完成。

## 安装

当前从源码安装，需要稳定版 [Rust](https://rustup.rs/) 和 Git。先获取代码。

```sh
git clone https://github.com/unfallenwill/jingwei.git
cd jingwei
```

**macOS / Linux**

```sh
cargo install --path . --root ~/.local --locked
export PATH="$HOME/.local/bin:$PATH"
mkdir -p ~/.jingwei
chmod 700 ~/.jingwei
(umask 077; cp -n settings.example.json ~/.jingwei/settings.json)
```

**Windows PowerShell**

```powershell
cargo install --path . --locked
New-Item -ItemType Directory -Force "$env:USERPROFILE\.jingwei" | Out-Null
if (!(Test-Path "$env:USERPROFILE\.jingwei\settings.json")) {
    Copy-Item settings.example.json "$env:USERPROFILE\.jingwei\settings.json"
}
```

## 连接模型

打开 `~/.jingwei/settings.json`，Windows 对应 `%USERPROFILE%\.jingwei\settings.json`。

1. 将 `YOUR_API_KEY` 换成你的密钥。
2. 将两处 `YOUR_MODEL` 换成同一个模型 ID。
3. 使用其他兼容 Anthropic Messages 的服务时，修改 `base_url`，并按模型实际限制调整输出和上下文大小。

[查看配置示例与多模型设置](docs/configuration.md)

## 开始使用

进入你要处理的项目目录，运行 `jingwei`。试着问「这个项目从哪里启动？请列出关键文件。」

输入 `/help` 查看命令，按 **Ctrl+O** 查看模型请求和工具结果，输入 `/quit` 退出。

也可以直接执行一次任务，或继续上次的对话。

```sh
jingwei "解释这个项目的目录结构"
jingwei --continue "入口在哪里？"
```

Jingwei 会将相关代码发送给你配置的模型服务，默认在本地保存对话与工具结果。使用 `--no-session` 可关闭本地记录。

## 了解更多

- [使用指南与常见问题](docs/usage.md)
- [模型配置](docs/configuration.md)
- [会话与执行追踪](docs/sessions.md)
- [架构设计](docs/architecture.md)
- [开发与发布](docs/development.md)

[MIT License](LICENSE)
