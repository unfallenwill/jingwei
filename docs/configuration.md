# 模型配置

编辑 `~/.jingwei/settings.json`，Windows 对应 `%USERPROFILE%\.jingwei\settings.json`。重启 Jingwei 后生效。服务需要支持 Anthropic Messages 流式协议。不要把密钥提交到仓库。

## 连接第一个模型

把 [配置模板](../settings.example.json) 复制到上述位置。将两处 `YOUR_MODEL` 换成相同的模型 ID，填入 `YOUR_API_KEY`，按服务调整地址和限制。

```json
{
  "default_model": "main/YOUR_MODEL",
  "providers": {
    "main": {
      "base_url": "https://api.anthropic.com",
      "api_key": "YOUR_API_KEY",
      "models": {
        "YOUR_MODEL": {
          "max_tokens": 8192,
          "context_size": 200000
        }
      }
    }
  }
}
```

默认不指定推理强度。服务地址填写基础地址，程序自动追加 `/v1/messages`。如果遇到 401，请检查密钥与服务地址是否匹配。遇到 404，请检查是否多写了请求路径，以及模型 ID 是否正确。

## 配置多个模型

下面的示例包含两个模型，并为其中一个模型单独设置默认推理等级。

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
