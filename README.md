# jingwei · 精卫

jingwei 是一个使用 Anthropic Messages 协议的单代理编码助手。它在启动目录中查找、阅读和修改代码。终端界面与脚本模式共用同一个执行循环。

模型只可以调用 **Glob、Read、Edit、Grep**。jingwei 没有命令执行、MCP 或后台代理能力。构建、测试和质量评估由使用者或 CI 执行。

## 开始使用

使用当前稳定版 Rust 构建。

```sh
cargo build --release --locked
```

将 [settings.example.json](settings.example.json) 的内容复制到用户目录下的 `~/.jingwei/settings.json`，填写自己的密钥与模型名。Windows 用户目录取自 `USERPROFILE`。请限制配置文件的读取权限，不要将凭据提交到仓库。

```json
{
  "default_model": "main/YOUR_MODEL",
  "default_effort": "high",
  "max_turns": 100,
  "providers": {
    "main": {
      "base_url": "https://api.anthropic.com",
      "api_key": "YOUR_API_KEY",
      "models": {
        "YOUR_MODEL": {
          "max_tokens": 8192,
          "context_size": 200000,
          "thinking_level_map": {
            "minimal": null,
            "xhigh": "high",
            "max": "max"
          }
        },
        "YOUR_FAST_MODEL": {
          "max_tokens": 4096,
          "context_size": 128000,
          "effort": "low"
        }
      }
    }
  }
}
```

`default_model` 使用 `供应商名/模型ID`，只在第一个斜杠处分割。供应商名自定，同一连接下的模型共享地址和密钥。模型 ID 原样传给服务。请求路径为 `{base_url}/v1/messages`，使用 `x-api-key` 并请求流式输出。使用可信的 HTTPS 地址，本地测试可使用 HTTP。

### 推理强度

新会话优先使用启动参数 `--effort`，其次是模型的 `effort`、全局 `default_effort`。都未配置时，省略请求中的 `output_config`，由服务决定。可选的模型字段 `thinking` 和 `cache_control` 接受对象，独立传给服务。

每个模型可用 `thinking_level_map` 把用户选择的等级映射到服务接收的 `output_config.effort`。字符串指定发送值，`null` 隐藏并禁用该等级。示例中 `xhigh` 发送 `high`，`max` 发送 `max`，`minimal` 不可选。请按模型实际支持的取值填写。

| 选择的等级 | 未指定映射时的行为 |
|---|---|
| `off` | 省略 effort 参数，保留原来的 thinking 设置 |
| `minimal` | 发送 `low` |
| `low`、`medium`、`high` | 原样发送 |
| `xhigh`、`max` | 必须在映射中显式启用 |

完全不支持 effort 的模型可单独设置 `"effort": "off"` 并省略映射，该模型只允许 off。全局默认等级在某个模型不可用时，需为该模型单独指定可用默认值。配置会在启动时完整校验，服务拒绝某个等级时不会自动降级。

`max_tokens` 限制单次回答长度。`context_size` 是对话裁剪预算，按序列化后约 3 字节一个 token 估算。裁剪保留当前任务和最近的工具结果，实际请求仍可能超过服务限制。`max_turns` 限制每个任务的模型轮数，默认 100，重试不占新一轮。

配置只在启动时读取。没有登录向导、供应商默认值或 jingwei 专属环境变量。系统目录定位仍使用 `HOME` 或 `USERPROFILE`，终端尊重 `NO_COLOR`。0.3 版本采用新格式，旧配置需手动替换，旧会话不会被迁移或覆盖。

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

## 对话与执行追踪

对话区沿用终端配色和原生滚动历史。状态栏固定在底部，菜单或活动区收起后，后续消息会优先填充空白。蓝色标记输入和选择，黄色标记当前活动或警告，红色标记错误。设置 `NO_COLOR` 可关闭颜色。

最终回答支持标题、粗体、列表、引用和围栏代码块。行内代码保留反引号，单星号保留原文。Trace 和非交互输出不应用 Markdown 样式。

任务执行时，对话区用最多四行临时预览显示最近的模型说明。下方两行显示当前操作、耗时和累计进度。模型响应确认后才写入对话历史。任务结束时收起过程说明，保留用户输入、搜索和读取统计、文件变更、最终回答及耗时。任务中断或失败时仍会列出已确认的变更，无法确认的写入单独警告。

每个变更文件占一行，`A` 表示新增，`M` 表示修改，右侧显示有内容变化的编辑次数。`↺` 表示本轮编辑已恢复原内容，`!` 表示变更链不连续或结果未知。统计来自当前任务的工具记录，不扫描工作区。重复读取相同文件只计一次。

按 **Ctrl+O** 打开当前会话的 Trace。任务会继续执行。时间线以每次任务开始为零点，显示请求尝试、模型返回的文字与可见思考、工具调用、结果和耗时。工具时间按记录的完成时间与耗时估算。详情展示工具实际返回的内容，包含原有的截断标记。查看历史不会重新执行工具。

| 操作 | 快捷键 |
|---|---|
| 选择事件、滚动详情 | ↑ ↓ 或 k j |
| 查看选中事件的完整内容 | Enter |
| 翻页 | PgUp / PgDn |
| 首尾定位 | g / G 或 Home / End |
| 返回上一级 | Esc 或 q |
| 从任意层级返回对话 | Ctrl+O |

时间线默认跟随最新事件。向上浏览会暂停跟随，按 G 恢复。续聊时对话区只展示上次任务摘要，Trace 仍可查看完整历史。切换模型或等级会开始新的 Trace。`--no-session` 仍可在当前进程中查看 Trace，退出后不保留。长会话的内存占用随执行记录增加。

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

## 会话与归因

两种模式默认都写入 `~/.jingwei/sessions/<工作区路径摘要>/<会话 ID>.jsonl`。TUI 输入历史单独保存在 `~/.jingwei/history.json`。`--no-session` 禁用这两项持久化，不能与续聊参数一起使用。日志包含用户输入、模型内容、工具参数和代码片段，请按项目敏感数据管理。

`--list` 按新到旧列出当前工作区的 v2 会话 ID，`--continue` 选最新一个。旧格式仅保留在磁盘上。恢复使用原会话的等级，修改默认值不会改变它。恢复时校验工作区、供应商、模型、服务地址、实际映射及运行参数。不同参数需要开启新会话。允许轮换密钥，禁止同时写入同一会话。恢复不会重放工具，也不会继承上次进程的文件读取记录。

每行包含 `type`、单调递增的 `seq` 和 Unix 毫秒时间戳 `time_ms`。文件头之后的每行都有 `run_id`。

| 事件 | 用于归因的字段 |
| --- | --- |
| `session` | 格式版本、会话 ID、工作区、供应商、模型、服务来源和地址摘要、程序版本、提示词摘要、所选 `effort`、实际发送的 `wire_effort`（省略时为 `null`）、上下文和输出上限、轮数上限、可选的 thinking 和缓存设置 |
| `run_start` | 用户任务、运行模式 |
| `trim` | 从当前模型历史移除的消息起点（从 0 开始）和数量，磁盘记录保留 |
| `request` | `step`、`attempt`、消息数、请求字节数 |
| `response` | 耗时、用量、停止原因及包含工具调用的内容块 |
| `request_error` | 失败的轮次、尝试序号、耗时和错误 |
| `tool_result` | 调用 ID、状态、耗时、输出，可选的错误分类 `error_kind` 和规范化读取路径 `read_path`，写入成功时附带路径、行号、变更类型和前后摘要 |
| `run_end` | 总耗时、轮数、错误及 `completed`、`failed`、`cancelled`、`max_turns` 之一 |

外部评测使用会话 ID 和 `run_id` 关联一个任务。使用 `step`、`attempt` 关联请求和响应，再用响应中 `tool_use` 的 `id` 对应工具结果。Edit 的 `old` 和 `new` 在调用参数中，可与 `change` 的文件摘要核对。没有结束事件表示该任务未正常收尾。缺失工具结果时按结果未知处理。

日志只追加已完成事件。恢复时舍弃最后一个换行符之后未完成的记录，中间记录损坏会报错。写入失败会停止继续执行。会话不保存 HTTP 认证头或完整请求体。

### 离线比较工具效果

固定仓库起点、任务、模型和推理等级，每个版本各用新会话重复至少三次，每次恢复相同的工作区。先按会话 ID 关联外部测试或人工验收结果，单独统计任务通过率。`completed` 只表示执行结束。

按 `run_id` 分组，用调用 ID 关联 `response` 和 `tool_result`。比较首次 Edit 成功率、失败到成功所需的额外调用数、总调用数、Read 输出字节数和同一文件未变更时的重复读取范围。另看模型用量、`trim` 次数和总耗时的中位数。字节数衡量返回量，实际 token 消耗以模型报告为准。

## 工程结构与验证

[依赖图](docs/jingwei-deps.mmd) 展示生产模块的依赖关系。`settings` 负责配置校验、等级映射和模型解析。Agent 使用固定的 `ModelConfig`，由 Anthropic 模块将解析结果转换为请求体。binary 组装应用并选择前端。Agent 发出执行记录和实时进度。应用层统一为记录编号、计时和脱敏，向会话文件和终端分发同一条记录。对话区和 Trace 时间线基于同一份内存记录，流式预览不落盘。工具层集中检查工作区边界。TUI 将状态、输入处理、绘制与终端 I/O 分开。

```sh
cargo fmt --all -- --check
cargo check --tests --locked
cargo test --locked
cargo clippy --all-targets --locked
cargo build --release --locked
```

集成测试使用临时目录和本地回环 HTTP 服务，不需要真实密钥。架构测试使用 Rust 语法树检查生产代码的模块依赖。

## License

[MIT](LICENSE)
