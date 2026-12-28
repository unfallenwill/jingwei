# 使用指南

## 安装和升级

当前版本请按 [快速开始](../README.md) 从源码安装。更新本地仓库后重新执行安装命令即可升级。

### 验证试构建

从开发分支的 [Actions](https://github.com/unfallenwill/jingwei/actions) 中选择已成功的 Distribution 运行，下载 `jingwei-distribution` 并解压。试构建中的脚本绑定正式发布地址，首发前请手动安装二进制。

| 系统 | Intel / AMD 64 位 | ARM64 |
|---|---|---|
| Linux（glibc） | `jingwei-linux-x86_64` | `jingwei-linux-aarch64` |
| macOS | `jingwei-macos-x86_64` | `jingwei-macos-aarch64` |
| Windows | `jingwei-windows-x86_64.exe` | `jingwei-windows-aarch64.exe` |

在解压目录下，Linux 运行 `sha256sum -c SHA256SUMS`，macOS 运行 `shasum -a 256 -c SHA256SUMS`。Windows 用 `Get-FileHash .\文件名.exe -Algorithm SHA256` 与 `SHA256SUMS` 对照。校验和可以发现损坏，仍需确认下载来源可信。本项目暂未提供代码签名和 Apple 公证，遇到系统警告时先核对来源和文件，或选择源码构建。

校验完成后，将对应文件复制到以下位置。Unix 上执行 `chmod +x ~/.local/bin/jingwei`。首次使用请按 [配置说明](configuration.md) 填写模型信息。

- Linux / macOS 使用 `~/.local/bin/jingwei`。
- Windows 使用 `%LOCALAPPDATA%\Programs\jingwei\jingwei.exe`。

### 发布版安装脚本

正式发布时，脚本会在上述位置安装程序，并询问服务地址、模型 ID 和密钥。直接回车接受默认地址。密钥隐藏输入，保存在本地配置中。安装过程不会调用模型。跳过配置或无交互终端时，脚本创建模板供手动填写。

重复运行脚本可升级，已有配置和会话会保留。Windows 替换失败时，关闭所有正在运行的 Jingwei 进程后重试。请统一使用一种安装方式，避免 PATH 中存在多个版本。

### 找不到命令

用 `jingwei --version` 确认安装。Unix 上用 `command -v jingwei` 查看实际路径。若目录不在 PATH 中，可将下方命令写入 Bash 的 `~/.bashrc` 或 Zsh 的 `~/.zshrc`，并在当前终端执行一次。

```sh
export PATH="$HOME/.local/bin:$PATH"
```

Fish 执行 `fish_add_path "$HOME/.local/bin"`。Windows 发布版脚本更新用户 PATH 和当前 PowerShell 会话。手动安装时将对应目录添加到用户 PATH，重新打开终端并用 `Get-Command jingwei` 检查。通过 Cargo 默认路径安装的版本位于 `%USERPROFILE%\.cargo\bin`。

### 卸载

通过 Cargo 安装时，用相同的安装根目录执行 `cargo uninstall jingwei --root ~/.local`，Windows 默认安装使用 `cargo uninstall jingwei`。手动或脚本安装时删除对应可执行文件，Windows 可同时移除该用户 PATH 条目。配置和会话位于用户目录的 `.jingwei` 下，确认不再需要后再单独清理。

## 终端与脚本

以下示例假设已将构建得到的 `jingwei` 放在 PATH 中。请先进入需要处理的项目目录。

```sh
jingwei
jingwei --model main/YOUR_FAST_MODEL
jingwei --effort high "审查当前项目"
jingwei "找到用户注册的入口"
jingwei --no-session "检查文档中的错误链接"
jingwei < task.txt > answer.txt
jingwei --list
jingwei --continue
jingwei --resume SESSION_ID "继续上一个任务"
```

- 无参数且输入输出均为终端时进入 TUI。Enter 提交，Ctrl-J 换行，Ctrl-O 切换对话与执行追踪，Ctrl-C 取消任务，再按一次可退出运行中的任务界面。
- `/model` 列出模型，`/model main/YOUR_FAST_MODEL` 切换模型并使用其默认等级。`/effort` 查看当前等级和可选范围，`/effort high` 调整等级，`/effort default` 恢复该模型在配置文件中的默认值。
- **每次更改模型或等级都开启新会话**，即使两个等级映射到同一发送值。新会话不携带旧对话或文件读取记录。重选当前项、参数非法或切换失败时保留原会话。所有选择只在当前进程生效，配置文件保持不变。`/help` 查看命令，`/quit` 退出。
- 传入任务参数时执行一次。没有任务参数且标准输入是管道时，读取全部输入作为一个任务。标准输出只包含最终答案。会话 ID、工具进度和错误写入标准错误。
- 退出码 0 表示模型给出了最终回答，1 表示执行失败或达到轮数上限，2 表示参数或配置错误，130 表示用户中断。代码正确性需另行验证。

输入 `/` 查看命令。Tab 补全，Esc 收起菜单并保留输入。Enter 提交你输入的原文，使用方向键明确选择候选后，Enter 接受并执行该选项。单独输入 `/` 后按 Enter 不会执行命令。

标准输入和任务参数二选一。提供参数时程序忽略标准输入。按 Ctrl+O 查看[会话与执行追踪](sessions.md)。

## 文件工具

| 工具 | 参数 | 行为 |
| --- | --- | --- |
| Glob | `pattern`, `path?`, `offset?` | 相对指定目录匹配文件，返回工作区相对路径 |
| Grep | `pattern`, `path?`, `glob?`, `offset?` | Rust 正则逐行搜索，返回 `路径:行号:内容` |
| Read | `path`, `around?`, `offset?`, `limit?`, `byte_offset?` | 按位置或范围读取 UTF-8 原文 |
| Edit | `path`, `old`, `new` | 精确替换唯一一处原文，空 `new` 删除匹配文本 |

如果 Grep 返回 `src/settings.rs:287:    pub fn resolve(`，用 `Read({"path":"src/settings.rs","around":287})` 即可查看附近代码。默认窗口是第 187–386 行。只需要特定范围时，用 `{"path":"src/settings.rs","offset":280,"limit":40}` 读取第 280–319 行。`around` 与 `offset` 互斥。

- Read 默认从第 1 行开始，最多 200 行、16 KiB 正文。`limit` 可指定 1–2,000 行，字节上限保持不变。定位阅读优先保留目标行。超长单行会给出 `offset` 和行内从 0 开始的 `byte_offset`，按提示一起传入即可续读。
- Glob 和 Grep 按文件名稳定遍历，每页最多 100 项、16 KiB 正文。搜索的 `offset` 是从 1 开始的结果序号，Read 的 `offset` 是从 1 开始的行号。分页会重新扫描当前文件或目录，不保存快照。
- Grep 每个匹配行最多显示 512 字节，过长时展示首个匹配附近的片段。超过 1 MiB 的行会跳过并报告。目录搜索跳过大于 8 MiB 的文件，显式指定单个文件可以流式搜索。Glob 只列路径。
- Read 允许按需查看超过 8 MiB 的文本文件，仅读取所需范围并提示只读。可编辑文件即使只读取一行，也会流式校验完整内容并计算摘要，以检测其他位置的改动。根目录 `AGENTS.md` 自动加载仍受 8 MiB 上限约束。

文件操作以启动目录为根。拒绝父目录跳转、越界符号链接及特殊文件。仅自动加载根目录的 `AGENTS.md`，子目录指令可由 Read 读取。搜索不跟随目录树中的符号链接，通常跳过版本控制、常见构建和依赖目录以及 `.jingwei`。

Edit 新建文件时传入空 `old`，会创建父目录，目标被抢先创建时拒绝覆盖。修改已有文件前必须 Read，空文件也一样。内容在读取后发生变化时要求重新读取。原文重复时返回前五个匹配位置的行号。替换内容与唯一匹配的原文相同时不写盘。写入使用同目录临时文件，替换已有文件时保留权限。中断已经开始的写入会等待其结果。

路径检查与写入之间仍有时间窗口。请在可信的工作目录运行，避免并发替换目录或符号链接。处理不可信项目时建议额外使用操作系统隔离。

工具只访问文件，无法执行构建、运行测试或调用 Shell。请在自己的终端或 CI 中验证修改。
