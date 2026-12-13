# Lumina MCP 2.0

Lumina MCP 是一个本地运行的 AI 图片渠道管理与 MCP 网关。2.0 版本使用 **Go** 重构为单进程服务：渠道配置在网页中维护，AI 客户端通过 MCP 调用已配置的图片模型。

本版本刻意收缩产品边界：不再提供画廊、历史图片存储、手动生图页或渠道连通性测试页。

## 为什么改用 Go

- 默认单个常驻进程，同时提供管理 API、静态页面与 MCP Streamable HTTP；也可由客户端启动 STDIO 子进程。
- 原生并发与较低运行开销，Windows 下可编译成单个 `.exe`。
- 使用官方 Go MCP SDK，支持 Streamable HTTP 与 STDIO 两种传输。
- 前端改为本地静态资源，不依赖 Tailwind、Alpine 或任何 CDN。

## 快速开始

需要 Go 1.25 或更高版本。

双击 `start_lumina.bat`，或在项目目录执行：

```powershell
go run .
```

服务默认提供三个主要入口：

- 管理页面：<http://127.0.0.1:26212/>
- OpenAI API：<http://127.0.0.1:26212/v1>
- MCP 后端：<http://127.0.0.1:26212/mcp>

首次启动前请复制 `.env.example` 为 `.env`，并修改其中的管理密钥。Windows 一键启动脚本会在 `.env` 不存在时自动完成复制。

## MCP 客户端配置

### Streamable HTTP（默认）

服务器地址：

```text
http://127.0.0.1:26212/mcp
```

为 MCP 客户端添加请求头：

```text
Authorization: Bearer <你的 LUMINA_MCP_KEY>
```

服务提供 `generate_image`、`list_available_models` 和 `pollinations_pip_get_generate_image` 三个工具。`generate_image` 参数包括 `prompt`、必填的 `model`，以及可选的 `provider_id` 和 `size`。使用 HTTP 传输时必须在请求头提供 `Authorization: Bearer <你的 LUMINA_MCP_KEY>`；Bearer 密钥不会作为工具参数传给模型。服务会自动选择已启用且匹配该模型的渠道。

### STDIO（本地客户端）

先构建程序，再由支持 STDIO 的 MCP 客户端启动：

```bash
go build -o lumina .
./lumina --stdio
```

Windows 下使用 `lumina.exe --stdio`。客户端配置示例（替换为实际绝对路径）：

```json
{
  "mcpServers": {
    "lumina": {
      "command": "/path/to/lumina",
      "args": ["--stdio"],
      "env": {
        "LUMINA_ENV_FILE": "/path/to/.env",
        "LUMINA_DB": "/path/to/lumina.db"
      }
    }
  }
}
```

STDIO 与 HTTP 注册相同的三个工具，直接读取本地 SQLite 配置，无需先启动 HTTP 服务，也无需传递 Bearer 密钥。请使用已有渠道配置的数据库绝对路径，避免客户端工作目录不同而打开空数据库。

STDIO 模式仅在 `127.0.0.1` 的随机端口提供临时图片链接，不启动管理页面、OpenAI API 或 HTTP MCP 入口，不占用默认的 26212 端口。客户端需要能访问同一机器上的回环地址才能显示临时图片；上游直接返回的公网图片链接不受影响。临时缓存随 STDIO 子进程退出而失效。标准输出仅用于 MCP JSON-RPC 消息，日志写入标准错误。

远程客户端继续使用 Streamable HTTP 和原有 Bearer 认证。

## 可用渠道

- 国内平台：Gitee AI、火山方舟、百度千帆、阿里云百炼、腾讯混元 TokenHub、硅基流动。
- 国际平台：OpenAI、xAI、Google Gemini、OpenRouter、Together AI、Stability AI。
- 模型托管平台：Replicate、fal.ai。
- 动漫图片平台：NovelAI。
- 创意生成平台：Pollinations。
- API 网关：New API（自建/公益/中转）。

<p style="color: #7b8191">提示：New API 除自建外，非官方渠道，随时可能关站，建议尽快用掉账户上的余额以保护自己财产。</p>

### Pollinations 两种接口

- 渠道 `Pollinations`：新版 Key 接口，使用 `https://gen.pollinations.ai/v1` 的 OpenAI 兼容生图协议。
- MCP 工具 `pollinations_pip_get_generate_image`：旧版 `PIP-GET` 协议，使用 `GET /prompt/{url_encoded_prompt}`；不依赖渠道配置，当前仅使用接口公开的 `sana` 默认模型。返回原始图片二进制经 Lumina 临时媒体缓存后的链接；旧接口属于 best-effort 兼容层，不承诺模型或尺寸长期稳定。

渠道页支持手动维护模型，也支持加载上游模型列表或项目内置的官方图片模型目录。服务不会按模型名称自动删减结果；用户通过搜索框选择真正需要的模型，只有选中的模型才会保存。API Key 只保存在本地 SQLite 数据库 `lumina.db` 中，读取渠道列表时不会返回 Key。

不同平台的请求协议由服务端分别适配，包括 Bearer、Google API Key、fal Key、JSON、multipart、异步任务轮询以及 Base64/ZIP 图片响应。上游返回 Base64、原始图片或 ZIP 时，Lumina 会先将图片写入进程内的临时媒体缓存，再向 MCP 和默认 OpenAI `url` 响应返回短期 HTTP 链接；图片数据不会直接进入 MCP 内容。临时链接默认有效 1 小时，缓存上限为 128 MB，超过上限时自动淘汰最早的图片，服务重启后链接立即失效。

NovelAI 的公开资料没有提供稳定的 HTTP API 合约，当前适配基于其图片生成端点，平台升级后可能需要同步调整。

## OpenAI API 兼容

OpenAI 兼容客户端使用以下配置：

```text
Base URL: http://127.0.0.1:26212/v1
API Key:  <你的 LUMINA_MCP_KEY>
```

当前提供与图片生成相关的 OpenAI 接口：

- `GET /v1/models`：列出所有已启用渠道中由用户选择的模型。
- `GET /v1/models/{model}`：读取单个模型。
- `POST /v1/images/generations`：按 `model` 将图片生成请求路由到对应渠道。

默认的 `response_format=url` 始终返回可直接访问的 HTTP 链接。只有调用方明确请求 `response_format=b64_json` 时，兼容接口才会在 JSON 响应中返回 Base64；MCP 工具不会采用这种格式。

先查询已启用模型，使用返回的完整 `channel/model` ID：

```bash
curl http://127.0.0.1:26212/v1/models \
  -H "Authorization: Bearer <你的 LUMINA_MCP_KEY>"
```

例如渠道名称为 `OpenAI` 且模型为 `Qwen-Image` 时，返回 `OpenAI/Qwen-Image`；应始终使用实际返回的完整 ID：

```bash
curl http://127.0.0.1:26212/v1/images/generations \
  -H "Authorization: Bearer <你的 LUMINA_MCP_KEY>" \
  -H "Content-Type: application/json" \
  -d '{"model":"<model-id-from-v1-models>","prompt":"月光下的未来城市","size":"1024x1024"}'
```

该兼容层面向图片模型，不提供 `/v1/chat/completions` 等文本聊天接口。

## 配置文件

本地配置统一放在项目根目录的 `.env`：

```dotenv
LUMINA_ADDR=127.0.0.1:26212
LUMINA_MCP_KEY=请替换为自己的长随机密钥
LUMINA_DB=lumina.db
```

`.env` 已被 Git 忽略，不应提交；可提交的配置模板是 `.env.example`。进程环境变量的优先级高于 `.env`，部署时也可以通过 `LUMINA_ENV_FILE` 指定其他配置文件路径。

| 变量 | 默认值 | 作用 |
| --- | --- | --- |
| `LUMINA_ADDR` | `127.0.0.1:26212` | 服务监听地址；默认只允许本机访问。 |
| `LUMINA_MCP_KEY` | `lumina-mcp-key` | 管理页面与 MCP 共用的 Bearer 密钥。 |
| `LUMINA_DB` | `lumina.db` | SQLite 数据库路径。 |
| `LUMINA_ENV_FILE` | `.env` | 要读取的配置文件路径。 |

## 构建单文件程序

```powershell
go build -o lumina.exe .
```

生成的 `lumina.exe` 可在安装了所需根证书的 Windows 机器上直接运行，无需 Python 环境。
