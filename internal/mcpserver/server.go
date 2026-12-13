package mcpserver

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"
	"github.com/waslesy/lumina-mcp/internal/domain"
	"github.com/waslesy/lumina-mcp/internal/generate"
	"github.com/waslesy/lumina-mcp/internal/httporigin"
)

type GenerateImageInput struct {
	Prompt     string `json:"prompt" jsonschema:"图片内容的详细描述"`
	ProviderID *int64 `json:"provider_id,omitempty" jsonschema:"可选的渠道 ID；省略时自动选择"`
	Model      string `json:"model" jsonschema:"必填：list_available_models 返回的 channel/model 完整标识；禁止裸模型名"`
	Size       string `json:"size,omitempty" jsonschema:"图片尺寸，例如 1024x1024"`
}

type PollinationsPIPGenerateImageInput struct {
	Prompt string `json:"prompt" jsonschema:"必填：图片内容的详细描述"`
	Width  int    `json:"width,omitempty" jsonschema:"图片宽度，默认 1024"`
	Height int    `json:"height,omitempty" jsonschema:"图片高度，默认 1024"`
	Seed   *int   `json:"seed,omitempty" jsonschema:"可选：随机种子；服务端是否严格支持须以实际结果为准"`
}

type ListAvailableModelsOutput struct {
	Models []domain.Model `json:"models"`
}

func newServer(generator *generate.Service, mediaOrigin string) *mcp.Server {
	resolveURL := func(ctx context.Context, value string) string {
		origin := mediaOrigin
		if origin == "" {
			origin = httporigin.FromContext(ctx)
		}
		return httporigin.Resolve(origin, value)
	}
	server := mcp.NewServer(&mcp.Implementation{Name: "lumina-mcp", Version: "2.0.0"}, nil)
	mcp.AddTool(server, &mcp.Tool{
		Name:        "generate_image",
		Description: "通过 Lumina 已配置的图片渠道生成图片。返回的 Markdown 图片应直接渲染给用户。",
	}, func(ctx context.Context, _ *mcp.CallToolRequest, input *GenerateImageInput) (*mcp.CallToolResult, any, error) {
		if err := validateGenerateImageInput(input); err != nil {
			return &mcp.CallToolResult{
				IsError: true,
				Content: []mcp.Content{&mcp.TextContent{Text: "生成失败：" + err.Error()}},
			}, nil, nil
		}
		result, err := generator.Generate(ctx, domain.GenerateInput{
			Prompt: input.Prompt, ProviderID: input.ProviderID, Model: input.Model, Size: input.Size,
		})
		if err != nil {
			return &mcp.CallToolResult{
				IsError: true,
				Content: []mcp.Content{&mcp.TextContent{Text: "生成失败：" + err.Error()}},
			}, nil, nil
		}
		result.URL = resolveURL(ctx, result.URL)
		text := fmt.Sprintf("### 创作完成\n\n![Lumina Creation](%s)\n\n- **Model**: `%s`\n- **Provider**: `%s`\n- **Size**: `%s`\n- [查看原图](%s)",
			result.URL, result.Model, result.Provider, result.Size, result.URL)
		return &mcp.CallToolResult{Content: []mcp.Content{&mcp.TextContent{Text: text}}}, nil, nil
	})
	mcp.AddTool(server, &mcp.Tool{
		Name:        "list_available_models",
		Description: "列出当前渠道和模型均已启用、未删除且允许调用的模型。调用图片生成时必须使用返回的 id（channel/model），不能使用裸模型名。",
	}, func(ctx context.Context, _ *mcp.CallToolRequest, _ *struct{}) (*mcp.CallToolResult, any, error) {
		models, err := generator.StoreListAvailableModels(ctx)
		if err != nil {
			return &mcp.CallToolResult{IsError: true, Content: []mcp.Content{&mcp.TextContent{Text: "查询模型失败：" + err.Error()}}}, nil, nil
		}
		data, _ := json.Marshal(map[string]any{"models": models})
		return &mcp.CallToolResult{Content: []mcp.Content{&mcp.TextContent{Text: string(data)}}}, nil, nil
	})
	mcp.AddTool(server, &mcp.Tool{
		Name:        "pollinations_pip_get_generate_image",
		Description: "使用 Pollinations PIP-GET 旧版路径式图片接口生成图片。此工具独立于已配置渠道；当前接口仅公开 sana 默认模型，prompt 位于 URL Path，响应为原始图片二进制。",
	}, func(ctx context.Context, _ *mcp.CallToolRequest, input *PollinationsPIPGenerateImageInput) (*mcp.CallToolResult, any, error) {
		if input == nil {
			return &mcp.CallToolResult{IsError: true, Content: []mcp.Content{&mcp.TextContent{Text: "生成失败：请求参数不能为空"}}}, nil, nil
		}
		result, err := generator.GeneratePollinationsPIP(ctx, generate.PollinationsPIPInput{
			Prompt: input.Prompt, Width: input.Width, Height: input.Height, Seed: input.Seed,
		})
		if err != nil {
			return &mcp.CallToolResult{IsError: true, Content: []mcp.Content{&mcp.TextContent{Text: "生成失败：" + err.Error()}}}, nil, nil
		}
		result.URL = resolveURL(ctx, result.URL)
		text := fmt.Sprintf("### 创作完成\n\n![Pollinations Creation](%s)\n\n- **Model**: `%s`\n- **Provider**: `%s`\n- **Size**: `%s`\n- [查看原图](%s)",
			result.URL, result.Model, result.Provider, result.Size, result.URL)
		return &mcp.CallToolResult{Content: []mcp.Content{&mcp.TextContent{Text: text}}}, nil, nil
	})

	return server
}

func RunStdio(ctx context.Context, generator *generate.Service, mediaOrigin string) error {
	return newServer(generator, mediaOrigin).Run(ctx, &mcp.StdioTransport{})
}

func New(generator *generate.Service) http.Handler {
	server := newServer(generator, "")
	handler := mcp.NewStreamableHTTPHandler(func(*http.Request) *mcp.Server { return server }, &mcp.StreamableHTTPOptions{
		SessionTimeout: 30 * time.Minute,
	})
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		origin := httporigin.FromRequest(r)
		handler.ServeHTTP(w, r.WithContext(httporigin.WithContext(r.Context(), origin)))
	})
}

func validateGenerateImageInput(input *GenerateImageInput) error {
	if input == nil || strings.TrimSpace(input.Model) == "" {
		return errors.New("model ID 为必填参数")
	}
	return nil
}
