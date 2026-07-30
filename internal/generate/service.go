package generate

import (
	"archive/zip"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime"
	"mime/multipart"
	"net/http"
	"net/url"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/waslesy/lumina-mcp/internal/domain"
	"github.com/waslesy/lumina-mcp/internal/store"
)

type Service struct {
	store     *store.Store
	client    *http.Client
	mediaOnce sync.Once
	media     *temporaryMediaStore
}

const pollinationsPIPBaseURL = "https://image.pollinations.ai/prompt/"

// PollinationsPIPInput describes the legacy keyless Pollinations image URL API.
// It intentionally remains separate from the API-key-based Pollinations channel.
type PollinationsPIPInput struct {
	Prompt string
	Width  int
	Height int
	Seed   *int
}

func New(s *store.Store) *Service {
	return &Service{
		store:  s,
		client: &http.Client{Timeout: 120 * time.Second},
		media:  newTemporaryMediaStore(defaultMediaTTL, defaultMediaMaxBytes),
	}
}

func (s *Service) StoreListAvailableModels(ctx context.Context) ([]domain.Model, error) {
	return s.store.ListAvailableModels(ctx)
}

func (s *Service) temporaryMedia() *temporaryMediaStore {
	s.mediaOnce.Do(func() {
		if s.media == nil {
			s.media = newTemporaryMediaStore(defaultMediaTTL, defaultMediaMaxBytes)
		}
	})
	return s.media
}

func (s *Service) cacheImage(data []byte, contentType string) (string, error) {
	return s.temporaryMedia().save(data, contentType)
}

func (s *Service) MediaHandler() http.Handler {
	return s.temporaryMedia()
}

func (s *Service) ReadMedia(mediaPath string) ([]byte, string, bool) {
	return s.temporaryMedia().read(mediaPath)
}

func NormalizeBaseURL(raw, providerType string) (string, error) {
	raw = strings.TrimRight(strings.TrimSpace(raw), "/")
	if raw == "" {
		switch providerType {
		case "newapi":
			return "", errors.New("New API 请自行填写渠道商提供的 API Base URL")
		case "gitee":
			raw = "https://ai.gitee.com/v1"
		case "volcengine":
			raw = "https://ark.cn-beijing.volces.com/api/v3"
		case "qianfan":
			raw = "https://qianfan.baidubce.com/v2"
		case "aliyun":
			raw = "https://dashscope.aliyuncs.com/api/v1"
		case "hunyuan":
			raw = "https://tokenhub.tencentmaas.com/v1/api/image"
		case "siliconflow":
			raw = "https://api.siliconflow.com/v1"
		case "xai":
			raw = "https://api.x.ai/v1"
		case "gemini":
			raw = "https://generativelanguage.googleapis.com/v1beta"
		case "openrouter":
			raw = "https://openrouter.ai/api/v1"
		case "together":
			raw = "https://api.together.ai/v1"
		case "stability":
			raw = "https://api.stability.ai"
		case "replicate":
			raw = "https://api.replicate.com/v1"
		case "fal":
			raw = "https://fal.run"
		case "novelai":
			raw = "https://image.novelai.net"
		case "pollinations":
			raw = "https://gen.pollinations.ai/v1"
		default:
			raw = "https://api.openai.com/v1"
		}
	}
	if !strings.Contains(raw, "://") {
		raw = "https://" + raw
	}
	if providerType == "gitee" && strings.Contains(raw, "api.gitee.com") {
		raw = strings.Replace(raw, "api.gitee.com", "ai.gitee.com", 1)
		if !strings.HasSuffix(raw, "/v1") {
			raw += "/v1"
		}
	}
	u, err := url.Parse(raw)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return "", errors.New("Base URL 格式无效")
	}
	return strings.TrimRight(u.String(), "/"), nil
}

var builtInModels = map[string][]string{
	"volcengine": {
		"doubao-seedream-5-0-pro-260628", "doubao-seedream-5-0-lite-260628",
		"doubao-seedream-4-5-251128", "doubao-seedream-4-0-250828",
	},
	"qianfan": {
		"qwen-image", "flux.1-schnell", "ernie-image-turbo", "irag-1.0",
	},
	"aliyun": {
		"wan2.7-image-pro", "wan2.7-image", "wan2.6-t2i", "qwen-image-2.0-pro",
		"qwen-image-2.0", "qwen-image", "z-image-turbo",
	},
	"hunyuan": {
		"hy-image-v3.0", "hy-image-lite", "HY-Image-3.0-Plus-4090-Tob-v1.0",
	},
	"xai": {
		"grok-imagine-image-quality", "grok-imagine-image",
	},
	"gemini": {
		"gemini-3.1-flash-lite-image", "gemini-3.1-flash-image",
		"gemini-3-pro-image", "gemini-2.5-flash-image",
	},
	"stability": {
		"stable-image-ultra", "stable-image-core", "sd3.5-large",
		"sd3.5-large-turbo", "sd3.5-medium",
	},
	"replicate": {
		"black-forest-labs/flux-schnell", "black-forest-labs/flux-dev",
		"google/nano-banana-pro", "bytedance/seedream-4",
	},
	"fal": {
		"fal-ai/flux/schnell", "fal-ai/flux/dev", "fal-ai/flux-pro/v1.1-ultra",
		"fal-ai/nano-banana-pro", "fal-ai/imagen4/preview/ultra",
	},
	"novelai": {
		"nai-diffusion-4-5-full", "nai-diffusion-4-5-curated",
		"nai-diffusion-4-full", "nai-diffusion-4-curated-preview", "nai-diffusion-3",
	},
}

func (s *Service) FetchModels(ctx context.Context, baseURL, apiKey, providerType string) ([]string, error) {
	baseURL, err := NormalizeBaseURL(baseURL, providerType)
	if err != nil {
		return nil, err
	}
	if models, ok := builtInModels[providerType]; ok {
		return append([]string(nil), models...), nil
	}
	ctx, cancel := context.WithTimeout(ctx, 12*time.Second)
	defer cancel()
	modelsURL := baseURL + "/models"
	if providerType == "openrouter" {
		modelsURL = baseURL + "/images/models"
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, modelsURL, nil)
	if err != nil {
		return nil, err
	}
	setOptionalAuth(req, apiKey, "Authorization")
	resp, err := s.client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("连接模型服务失败: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("模型服务返回 HTTP %d", resp.StatusCode)
	}
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
	if err != nil {
		return nil, err
	}
	var payload any
	if err := json.Unmarshal(raw, &payload); err != nil {
		return nil, fmt.Errorf("解析模型列表失败: %w", err)
	}
	models := extractModelIDs(payload)
	if len(models) == 0 {
		return nil, errors.New("上游没有返回任何模型")
	}
	return models, nil
}

func extractModelIDs(payload any) []string {
	var items []any
	switch value := payload.(type) {
	case []any:
		items = value
	case map[string]any:
		for _, key := range []string{"data", "models", "results"} {
			if list, ok := value[key].([]any); ok {
				items = list
				break
			}
		}
	}
	models := make([]string, 0, len(items))
	seen := make(map[string]bool)
	for _, rawItem := range items {
		item, ok := rawItem.(map[string]any)
		if !ok {
			continue
		}
		modelID := ""
		for _, key := range []string{"id", "model", "model_id"} {
			if value, ok := item[key].(string); ok && strings.TrimSpace(value) != "" {
				modelID = strings.TrimSpace(value)
				break
			}
		}
		if modelID == "" {
			owner, _ := item["owner"].(string)
			name, _ := item["name"].(string)
			if owner != "" && name != "" {
				modelID = owner + "/" + name
			}
		}
		if modelID != "" && !seen[modelID] {
			models = append(models, modelID)
			seen[modelID] = true
		}
	}
	return models
}

func (s *Service) Generate(ctx context.Context, input domain.GenerateInput) (domain.GenerateResult, error) {
	input.Prompt = strings.TrimSpace(input.Prompt)
	if input.Prompt == "" {
		return domain.GenerateResult{}, errors.New("prompt 不能为空")
	}
	input.Model = strings.TrimSpace(input.Model)
	if input.Model == "" || strings.EqualFold(input.Model, "auto") || strings.EqualFold(input.Model, "default") {
		return domain.GenerateResult{}, errors.New("model ID 不能为空")
	}
	if input.Size == "" {
		input.Size = "1024x1024"
	}
	if input.ProviderID != nil {
		provider, model, err := s.store.ResolveModelForProvider(ctx, *input.ProviderID, input.Model)
		if err != nil {
			return domain.GenerateResult{}, err
		}
		if provider.ProviderType == "volcengine" {
			input.Size = arkImageSize(input.Size)
		}
		if err := validateModelFeature(provider.ProviderType, model, input.Feature); err != nil {
			return domain.GenerateResult{}, err
		}
		resultURL, err := s.generateWithProvider(ctx, provider, input.Prompt, model, input.Size, input.ResponseFormat)
		if err != nil {
			return domain.GenerateResult{}, err
		}
		if err := s.store.IncrementUsage(ctx, provider.ID); err != nil {
			return domain.GenerateResult{}, fmt.Errorf("record provider usage: %w", err)
		}
		return domain.GenerateResult{URL: resultURL, Model: model, Size: input.Size, Provider: provider.Name}, nil
	}
	if !strings.Contains(input.Model, "/") {
		return domain.GenerateResult{}, errors.New("模型标识必须包含渠道，请使用“渠道/模型名称”格式，并先调用 list_available_models 查询可用模型")
	}
	provider, model, err := s.store.ResolveModel(ctx, input.Model)
	if err != nil {
		return domain.GenerateResult{}, err
	}
	if provider.ProviderType == "volcengine" {
		input.Size = arkImageSize(input.Size)
	}
	if err := validateModelFeature(provider.ProviderType, model, input.Feature); err != nil {
		return domain.GenerateResult{}, err
	}
	resultURL, err := s.generateWithProvider(ctx, provider, input.Prompt, model, input.Size, input.ResponseFormat)
	if err != nil {
		return domain.GenerateResult{}, err
	}
	if err := s.store.IncrementUsage(ctx, provider.ID); err != nil {
		return domain.GenerateResult{}, fmt.Errorf("记录渠道用量失败: %w", err)
	}
	return domain.GenerateResult{URL: resultURL, Model: model, Size: input.Size, Provider: provider.Name}, nil
}

func (s *Service) GeneratePollinationsPIP(ctx context.Context, input PollinationsPIPInput) (domain.GenerateResult, error) {
	endpoint, width, height, err := pollinationsPIPImageURL(input)
	if err != nil {
		return domain.GenerateResult{}, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return domain.GenerateResult{}, err
	}
	client := s.client
	if client == nil {
		client = http.DefaultClient
	}
	resp, err := client.Do(req)
	if err != nil {
		return domain.GenerateResult{}, fmt.Errorf("请求 Pollinations PIP 失败: %w", err)
	}
	defer resp.Body.Close()
	image, err := io.ReadAll(io.LimitReader(resp.Body, 32<<20))
	if err != nil {
		return domain.GenerateResult{}, err
	}
	if resp.StatusCode < http.StatusOK || resp.StatusCode >= http.StatusMultipleChoices {
		return domain.GenerateResult{}, upstreamError(resp.StatusCode, image)
	}
	contentType := strings.Split(resp.Header.Get("Content-Type"), ";")[0]
	if !strings.HasPrefix(contentType, "image/") {
		contentType = http.DetectContentType(image)
	}
	if !strings.HasPrefix(contentType, "image/") {
		return domain.GenerateResult{}, errors.New("Pollinations PIP 未返回图片数据")
	}
	resultURL, err := s.cacheImage(image, contentType)
	if err != nil {
		return domain.GenerateResult{}, err
	}
	return domain.GenerateResult{URL: resultURL, Model: "sana", Size: fmt.Sprintf("requested %dx%d", width, height), Provider: "Pollinations PIP"}, nil
}

func pollinationsPIPImageURL(input PollinationsPIPInput) (string, int, int, error) {
	prompt := strings.TrimSpace(input.Prompt)
	if prompt == "" {
		return "", 0, 0, errors.New("prompt 不能为空")
	}
	width, height := input.Width, input.Height
	if width == 0 {
		width = 1024
	}
	if height == 0 {
		height = 1024
	}
	if width < 1 || height < 1 {
		return "", 0, 0, errors.New("width 和 height 必须大于 0")
	}
	query := fmt.Sprintf("width=%d&height=%d", width, height)
	if input.Seed != nil {
		query += "&seed=" + strconv.Itoa(*input.Seed)
	}
	endpoint := pollinationsPIPBaseURL + url.PathEscape(prompt) + "?" + query + "&private=true"
	return endpoint, width, height, nil
}

// TestGenerate sends a one-off request using the form values as-is. It does
// not require the channel to be saved and deliberately skips model matching
// and advanced-feature capability checks.
func (s *Service) TestGenerate(ctx context.Context, provider domain.Provider, prompt, model, size string) (domain.GenerateResult, error) {
	prompt = strings.TrimSpace(prompt)
	if prompt == "" {
		prompt = "一张简洁的模型连通性测试图片"
	}
	model = strings.TrimSpace(model)
	if model == "" {
		return domain.GenerateResult{}, errors.New("model ID 不能为空")
	}
	if size == "" {
		size = "1024x1024"
	}
	if provider.ProviderType == "volcengine" {
		size = arkImageSize(size)
	}
	resultURL, err := s.generateWithProvider(ctx, provider, prompt, model, size, "")
	if err != nil {
		return domain.GenerateResult{}, err
	}
	return domain.GenerateResult{URL: resultURL, Model: model, Size: size, Provider: provider.Name}, nil
}

func selectProvider(providers []domain.Provider, providerID *int64, modelHint string) (domain.Provider, string, error) {
	if len(providers) == 0 {
		return domain.Provider{}, "", errors.New("没有已启用的渠道")
	}
	modelHint = strings.TrimSpace(modelHint)
	if strings.EqualFold(modelHint, "auto") || strings.EqualFold(modelHint, "default") || strings.EqualFold(modelHint, "none") || strings.EqualFold(modelHint, "null") {
		modelHint = ""
	}
	var selected *domain.Provider
	if providerID != nil {
		for i := range providers {
			if providers[i].ID == *providerID {
				selected = &providers[i]
				break
			}
		}
		if selected == nil {
			return domain.Provider{}, "", errors.New("指定渠道不存在或未启用")
		}
	}
	if selected == nil && modelHint != "" {
		for i := range providers {
			if canonicalModel(providers[i].Models, modelHint) != "" {
				selected = &providers[i]
				break
			}
		}
		if selected == nil {
			return domain.Provider{}, "", fmt.Errorf("模型 %q 未在任何已启用渠道中配置", modelHint)
		}
	}
	if selected == nil {
		selected = &providers[0]
	}
	model := canonicalModel(selected.Models, modelHint)
	if modelHint != "" && model == "" {
		return domain.Provider{}, "", fmt.Errorf("模型 %q 未在指定渠道中配置", modelHint)
	}
	if model == "" && len(selected.Models) > 0 {
		model = selected.Models[0]
	}
	if model == "" {
		return domain.Provider{}, "", fmt.Errorf("渠道 %q 尚未配置模型", selected.Name)
	}
	return *selected, model, nil
}

func canonicalModel(models []string, hint string) string {
	for _, model := range models {
		if strings.EqualFold(model, hint) {
			return model
		}
	}
	return ""
}

func (s *Service) generateWithProvider(ctx context.Context, p domain.Provider, prompt, model, size, responseFormat string) (string, error) {
	baseURL, err := NormalizeBaseURL(p.BaseURL, p.ProviderType)
	if err != nil {
		return "", err
	}
	p.BaseURL = baseURL
	switch p.ProviderType {
	case "gemini":
		return s.generateGemini(ctx, p, prompt, model, size)
	case "aliyun":
		return s.generateAliyun(ctx, p, prompt, model, size)
	case "hunyuan":
		return s.generateHunyuan(ctx, p, prompt, model, size)
	case "stability":
		return s.generateStability(ctx, p, prompt, model, size)
	case "replicate":
		return s.generateReplicate(ctx, p, prompt, model, size)
	case "fal":
		return s.generateFal(ctx, p, prompt, model, size)
	case "novelai":
		return s.generateNovelAI(ctx, p, prompt, model, size)
	default:
		return s.generateJSONImage(ctx, p, prompt, model, size, responseFormat)
	}
}

func (s *Service) generateJSONImage(ctx context.Context, p domain.Provider, prompt, model, size, responseFormat string) (string, error) {
	payload := map[string]any{"model": model, "prompt": prompt, "size": size}
	if responseFormat != "" {
		payload["response_format"] = responseFormat
	}
	switch p.ProviderType {
	case "openai":
		// GPT Image models return b64_json by default; the current Images API
		// does not document response_format for them. Lumina caches that payload.
		if strings.HasPrefix(strings.ToLower(model), "gpt-image") {
			delete(payload, "response_format")
		}
	case "gitee":
		payload["n"] = 1
		// Gitee documents b64_json for image generations. Lumina caches the
		// bytes and returns a short-lived URL, keeping Base64 out of MCP output.
		payload["response_format"] = "b64_json"
	case "volcengine":
		payload["watermark"] = false
	case "siliconflow":
		delete(payload, "size")
		delete(payload, "response_format")
		payload["image_size"] = size
	case "together":
		delete(payload, "size")
		width, height := parseSize(size)
		payload["width"], payload["height"] = width, height
		payload["n"] = 1
		if responseFormat == "" {
			payload["response_format"] = "url"
		} else if responseFormat == "b64_json" {
			payload["response_format"] = "base64"
		}
	case "xai":
		delete(payload, "size")
		payload["aspect_ratio"] = aspectRatio(size)
		resolution := strings.ToLower(resolutionTier(size))
		if resolution == "4k" {
			resolution = "2k"
		}
		payload["resolution"] = resolution
	case "openrouter":
		delete(payload, "response_format")
	case "pollinations":
		// Pollinations' OpenAI-compatible image API reliably returns b64_json.
		// Lumina caches it and returns a short-lived URL to callers instead.
		payload["response_format"] = "b64_json"
	case "qianfan":
		delete(payload, "response_format")
	}
	body, _ := json.Marshal(payload)
	endpoint := p.BaseURL + "/images/generations"
	if p.ProviderType == "openrouter" {
		endpoint = p.BaseURL + "/images"
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return "", err
	}
	setOptionalAuth(req, p.APIKey, "Authorization")
	req.Header.Set("Content-Type", "application/json")
	if p.ProviderType == "gitee" {
		req.Header.Set("X-Failover-Enabled", "true")
	}
	resp, err := s.client.Do(req)
	if err != nil {
		return "", fmt.Errorf("请求上游失败: %w", err)
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 32<<20))
	if err != nil {
		return "", err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return "", fmt.Errorf("上游返回 HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(raw)))
	}
	var result map[string]any
	if err := json.Unmarshal(raw, &result); err != nil {
		return "", fmt.Errorf("解析上游结果失败: %w", err)
	}
	if taskID, ok := result["task_id"].(string); ok && taskID != "" {
		return s.pollTask(ctx, p, taskID)
	}
	if resultURL := extractImageURL(result); resultURL != "" {
		return resultURL, nil
	}
	if data, contentType, ok := findBase64Image(result); ok {
		return s.cacheImage(data, contentType)
	}
	return "", errors.New("上游结果中没有图片 URL")
}

func (s *Service) generateHunyuan(ctx context.Context, p domain.Provider, prompt, model, size string) (string, error) {
	if strings.Contains(strings.ToLower(model), "lite") {
		payload := map[string]any{
			"model": model, "prompt": prompt, "size": size, "rsp_img_type": "url",
		}
		result, err := s.doJSON(ctx, http.MethodPost, p.BaseURL+"/lite", p.APIKey, "Authorization", payload, nil)
		if err != nil {
			return "", err
		}
		if imageURL := findImageURL(result); imageURL != "" {
			return imageURL, nil
		}
		return "", errors.New("混元响应中没有图片 URL")
	}

	payload := map[string]any{"model": model, "prompt": prompt}
	result, err := s.doJSON(ctx, http.MethodPost, p.BaseURL+"/submit", p.APIKey, "Authorization", payload, nil)
	if err != nil {
		return "", err
	}
	taskID := stringValue(result["id"])
	if taskID == "" {
		return "", errors.New("混元没有返回任务 ID")
	}
	return s.pollUntil(ctx, func() (map[string]any, error) {
		query := map[string]any{"model": model, "id": taskID}
		return s.doJSON(ctx, http.MethodPost, p.BaseURL+"/query", p.APIKey, "Authorization", query, nil)
	}, func(result map[string]any) (string, bool, error) {
		switch strings.ToLower(stringValue(result["status"])) {
		case "completed", "succeeded":
			imageURL := findImageURL(result)
			if imageURL == "" {
				return "", true, errors.New("混元任务成功但没有图片 URL")
			}
			return imageURL, true, nil
		case "failed", "canceled":
			return "", true, errors.New("混元图片生成任务失败")
		default:
			return "", false, nil
		}
	})
}

func (s *Service) generateGemini(ctx context.Context, p domain.Provider, prompt, model, size string) (string, error) {
	endpoint := p.BaseURL + "/models/" + url.PathEscape(strings.TrimPrefix(model, "models/")) + ":generateContent"
	payload := map[string]any{
		"contents": []any{map[string]any{
			"role":  "user",
			"parts": []any{map[string]any{"text": prompt}},
		}},
		"generationConfig": map[string]any{
			"responseModalities": []string{"IMAGE"},
			"imageConfig": map[string]any{
				"aspectRatio": aspectRatio(size),
				"imageSize":   resolutionTier(size),
			},
		},
	}
	result, err := s.doJSON(ctx, http.MethodPost, endpoint, p.APIKey, "x-goog-api-key", payload, nil)
	if err != nil {
		return "", err
	}
	if data, contentType, ok := findBase64Image(result); ok {
		return s.cacheImage(data, contentType)
	}
	return "", errors.New("Gemini 响应中没有图片数据")
}

func (s *Service) generateAliyun(ctx context.Context, p domain.Provider, prompt, model, size string) (string, error) {
	if strings.HasPrefix(strings.ToLower(model), "qwen-image") {
		payload := map[string]any{
			"model": model,
			"input": map[string]any{"messages": []any{map[string]any{
				"role": "user", "content": []any{map[string]any{"text": prompt}},
			}}},
			"parameters": map[string]any{
				"size": strings.ReplaceAll(size, "x", "*"), "watermark": false, "prompt_extend": true,
			},
		}
		result, err := s.doJSON(ctx, http.MethodPost, p.BaseURL+"/services/aigc/multimodal-generation/generation", p.APIKey, "Authorization", payload, nil)
		if err != nil {
			return "", err
		}
		if imageURL := findImageURL(result); imageURL != "" {
			return imageURL, nil
		}
		return "", errors.New("百炼响应中没有图片 URL")
	}

	taskSize := size
	if size == "1024x1024" {
		taskSize = "2K"
	}
	payload := map[string]any{
		"model": model,
		"input": map[string]any{"messages": []any{map[string]any{
			"role": "user", "content": []any{map[string]any{"text": prompt}},
		}}},
		"parameters": map[string]any{"size": taskSize, "n": 1, "watermark": false},
	}
	result, err := s.doJSON(ctx, http.MethodPost, p.BaseURL+"/services/aigc/image-generation/generation", p.APIKey, "Authorization", payload, map[string]string{"X-DashScope-Async": "enable"})
	if err != nil {
		return "", err
	}
	taskID := nestedString(result, "output", "task_id")
	if taskID == "" {
		return "", errors.New("百炼没有返回任务 ID")
	}
	return s.pollAliyunTask(ctx, p, taskID)
}

func (s *Service) pollAliyunTask(ctx context.Context, p domain.Provider, taskID string) (string, error) {
	return s.pollUntil(ctx, func() (map[string]any, error) {
		return s.doJSON(ctx, http.MethodGet, p.BaseURL+"/tasks/"+url.PathEscape(taskID), p.APIKey, "Authorization", nil, nil)
	}, func(result map[string]any) (string, bool, error) {
		status := strings.ToUpper(nestedString(result, "output", "task_status"))
		switch status {
		case "SUCCEEDED":
			imageURL := findImageURL(result)
			if imageURL == "" {
				return "", true, errors.New("百炼任务成功但没有图片 URL")
			}
			return imageURL, true, nil
		case "FAILED", "CANCELED", "UNKNOWN":
			return "", true, fmt.Errorf("百炼图片任务失败：%s", status)
		default:
			return "", false, nil
		}
	})
}

func (s *Service) generateStability(ctx context.Context, p domain.Provider, prompt, model, size string) (string, error) {
	endpoint := p.BaseURL + "/v2beta/stable-image/generate/core"
	if model == "stable-image-ultra" {
		endpoint = p.BaseURL + "/v2beta/stable-image/generate/ultra"
	} else if model != "stable-image-core" {
		endpoint = p.BaseURL + "/v2beta/stable-image/generate/sd3"
	}

	var body bytes.Buffer
	writer := multipart.NewWriter(&body)
	_ = writer.WriteField("prompt", prompt)
	_ = writer.WriteField("aspect_ratio", aspectRatio(size))
	_ = writer.WriteField("output_format", "png")
	if strings.HasSuffix(endpoint, "/sd3") {
		_ = writer.WriteField("model", model)
	}
	_ = writer.Close()

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, &body)
	if err != nil {
		return "", err
	}
	setOptionalAuth(req, p.APIKey, "Authorization")
	req.Header.Set("Accept", "application/json")
	req.Header.Set("Content-Type", writer.FormDataContentType())
	resp, err := s.client.Do(req)
	if err != nil {
		return "", fmt.Errorf("请求 Stability AI 失败: %w", err)
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 32<<20))
	if err != nil {
		return "", err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return "", upstreamError(resp.StatusCode, raw)
	}
	var result map[string]any
	if err := json.Unmarshal(raw, &result); err != nil {
		return "", fmt.Errorf("解析 Stability AI 响应失败: %w", err)
	}
	if encoded := stringValue(result["image"]); encoded != "" {
		data, err := base64.StdEncoding.DecodeString(encoded)
		if err != nil {
			return "", fmt.Errorf("decode Stability AI image: %w", err)
		}
		return s.cacheImage(data, "image/png")
	}
	return "", errors.New("Stability AI 响应中没有图片数据")
}

func (s *Service) generateReplicate(ctx context.Context, p domain.Provider, prompt, model, size string) (string, error) {
	width, height := parseSize(size)
	payload := map[string]any{
		"input": map[string]any{"prompt": prompt, "width": width, "height": height},
	}
	endpoint := p.BaseURL + "/models/" + strings.Trim(model, "/") + "/predictions"
	result, err := s.doJSON(ctx, http.MethodPost, endpoint, p.APIKey, "Authorization", payload, map[string]string{"Prefer": "wait=60"})
	if err != nil {
		return "", err
	}
	if strings.EqualFold(stringValue(result["status"]), "succeeded") {
		if imageURL := findImageURL(result["output"]); imageURL != "" {
			return imageURL, nil
		}
	}
	taskID := stringValue(result["id"])
	if taskID == "" {
		return "", errors.New("Replicate 没有返回预测任务 ID")
	}
	return s.pollUntil(ctx, func() (map[string]any, error) {
		return s.doJSON(ctx, http.MethodGet, p.BaseURL+"/predictions/"+url.PathEscape(taskID), p.APIKey, "Authorization", nil, nil)
	}, func(result map[string]any) (string, bool, error) {
		switch strings.ToLower(stringValue(result["status"])) {
		case "succeeded":
			imageURL := findImageURL(result["output"])
			if imageURL == "" {
				return "", true, errors.New("Replicate 任务成功但没有图片 URL")
			}
			return imageURL, true, nil
		case "failed", "canceled":
			return "", true, fmt.Errorf("Replicate 图片任务失败：%s", stringValue(result["error"]))
		default:
			return "", false, nil
		}
	})
}

func (s *Service) generateFal(ctx context.Context, p domain.Provider, prompt, model, size string) (string, error) {
	width, height := parseSize(size)
	payload := map[string]any{
		"prompt": prompt, "image_size": map[string]int{"width": width, "height": height}, "num_images": 1,
	}
	endpoint := strings.TrimRight(p.BaseURL, "/") + "/" + strings.TrimLeft(model, "/")
	result, err := s.doJSON(ctx, http.MethodPost, endpoint, p.APIKey, "fal", payload, nil)
	if err != nil {
		return "", err
	}
	if imageURL := findImageURL(result); imageURL != "" {
		return imageURL, nil
	}
	return "", errors.New("fal.ai 响应中没有图片 URL")
}

func (s *Service) generateNovelAI(ctx context.Context, p domain.Provider, prompt, model, size string) (string, error) {
	width, height := parseSize(size)
	payload := map[string]any{
		"input": prompt, "model": model, "action": "generate",
		"parameters": map[string]any{
			"width": width, "height": height, "scale": 5, "sampler": "k_euler_ancestral",
			"steps": 28, "n_samples": 1, "noise_schedule": "karras", "qualityToggle": true,
			"negative_prompt": "lowres, bad anatomy, bad hands, text, error, missing fingers, extra digits, cropped, worst quality, low quality, jpeg artifacts, signature, watermark, blurry",
		},
	}
	body, _ := json.Marshal(payload)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, p.BaseURL+"/ai/generate-image", bytes.NewReader(body))
	if err != nil {
		return "", err
	}
	setOptionalAuth(req, p.APIKey, "Authorization")
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/zip, image/*")
	resp, err := s.client.Do(req)
	if err != nil {
		return "", fmt.Errorf("请求 NovelAI 失败: %w", err)
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 32<<20))
	if err != nil {
		return "", err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return "", upstreamError(resp.StatusCode, raw)
	}
	if strings.Contains(resp.Header.Get("Content-Type"), "zip") || bytes.HasPrefix(raw, []byte("PK")) {
		imageBytes, contentType, err := firstImageFromZip(raw)
		if err != nil {
			return "", err
		}
		return s.cacheImage(imageBytes, contentType)
	}
	contentType := http.DetectContentType(raw)
	if strings.HasPrefix(contentType, "image/") {
		return s.cacheImage(raw, contentType)
	}
	return "", errors.New("NovelAI 返回了无法识别的图片格式")
}

func (s *Service) pollTask(ctx context.Context, p domain.Provider, taskID string) (string, error) {
	queryURL := p.BaseURL + "/async/task-result?task_id=" + url.QueryEscape(taskID)
	ticker := time.NewTicker(2 * time.Second)
	defer ticker.Stop()
	timeout := time.NewTimer(60 * time.Second)
	defer timeout.Stop()
	for {
		select {
		case <-ctx.Done():
			return "", ctx.Err()
		case <-timeout.C:
			return "", errors.New("图片生成任务超时")
		case <-ticker.C:
			req, _ := http.NewRequestWithContext(ctx, http.MethodGet, queryURL, nil)
			setOptionalAuth(req, p.APIKey, "Authorization")
			resp, err := s.client.Do(req)
			if err != nil {
				continue
			}
			raw, _ := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
			resp.Body.Close()
			if resp.StatusCode != http.StatusOK {
				continue
			}
			var result map[string]any
			if json.Unmarshal(raw, &result) != nil {
				continue
			}
			status := stringValue(result["status"])
			if status == "" {
				if task, ok := result["task"].(map[string]any); ok {
					status = stringValue(task["status"])
				}
			}
			switch strings.ToLower(status) {
			case "success", "task_status_succeed", "succeeded":
				if resultURL := extractImageURL(result); resultURL != "" {
					return resultURL, nil
				}
				if data, contentType, ok := findBase64Image(result); ok {
					return s.cacheImage(data, contentType)
				}
				return "", errors.New("任务成功但没有图片 URL")
			case "failed", "task_status_failed":
				return "", errors.New("上游图片生成失败")
			}
		}
	}
}

func extractImageURL(result map[string]any) string {
	return findImageURL(result)
}

func stringValue(v any) string {
	s, _ := v.(string)
	return s
}

func (s *Service) doJSON(
	ctx context.Context,
	method, endpoint, apiKey, authMode string,
	payload any,
	extraHeaders map[string]string,
) (map[string]any, error) {
	var body io.Reader
	if payload != nil {
		encoded, err := json.Marshal(payload)
		if err != nil {
			return nil, err
		}
		body = bytes.NewReader(encoded)
	}
	req, err := http.NewRequestWithContext(ctx, method, endpoint, body)
	if err != nil {
		return nil, err
	}
	setOptionalAuth(req, apiKey, authMode)
	if payload != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	for key, value := range extraHeaders {
		req.Header.Set(key, value)
	}
	resp, err := s.client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("请求上游失败: %w", err)
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 32<<20))
	if err != nil {
		return nil, err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, upstreamError(resp.StatusCode, raw)
	}
	var result map[string]any
	if err := json.Unmarshal(raw, &result); err != nil {
		return nil, fmt.Errorf("解析上游响应失败: %w", err)
	}
	return result, nil
}

func setOptionalAuth(req *http.Request, apiKey, authMode string) {
	apiKey = strings.TrimSpace(apiKey)
	if apiKey == "" {
		return
	}
	switch authMode {
	case "x-goog-api-key":
		req.Header.Set(authMode, apiKey)
	case "fal":
		req.Header.Set("Authorization", "Key "+apiKey)
	default:
		req.Header.Set(authMode, "Bearer "+apiKey)
	}
}

func upstreamError(status int, raw []byte) error {
	message := strings.TrimSpace(string(raw))
	if len(message) > 1200 {
		message = message[:1200] + "…"
	}
	return fmt.Errorf("上游返回 HTTP %d: %s", status, message)
}

func (s *Service) pollUntil(
	ctx context.Context,
	fetch func() (map[string]any, error),
	check func(map[string]any) (string, bool, error),
) (string, error) {
	ticker := time.NewTicker(2 * time.Second)
	defer ticker.Stop()
	timeout := time.NewTimer(95 * time.Second)
	defer timeout.Stop()
	for {
		result, err := fetch()
		if err == nil {
			if imageURL, done, checkErr := check(result); done {
				return imageURL, checkErr
			}
		}
		select {
		case <-ctx.Done():
			return "", ctx.Err()
		case <-timeout.C:
			return "", errors.New("图片生成任务超时")
		case <-ticker.C:
		}
	}
}

func nestedString(value any, keys ...string) string {
	current := value
	for _, key := range keys {
		object, ok := current.(map[string]any)
		if !ok {
			return ""
		}
		current = object[key]
	}
	return stringValue(current)
}

func findImageURL(value any) string {
	switch current := value.(type) {
	case string:
		if strings.HasPrefix(current, "https://") || strings.HasPrefix(current, "http://") {
			return current
		}
	case []any:
		for _, item := range current {
			if result := findImageURL(item); result != "" {
				return result
			}
		}
	case map[string]any:
		for _, key := range []string{"url", "image_url", "image"} {
			if result := findImageURL(current[key]); result != "" {
				return result
			}
		}
		for _, key := range []string{"output", "data", "results", "images", "choices", "message", "content"} {
			if result := findImageURL(current[key]); result != "" {
				return result
			}
		}
		for _, item := range current {
			if result := findImageURL(item); result != "" {
				return result
			}
		}
	}
	return ""
}

func findBase64Image(value any) ([]byte, string, bool) {
	switch current := value.(type) {
	case string:
		const marker = ";base64,"
		if strings.HasPrefix(current, "data:image/") {
			index := strings.Index(current, marker)
			if index > len("data:") {
				data, err := base64.StdEncoding.DecodeString(current[index+len(marker):])
				if err == nil {
					return data, current[len("data:"):index], true
				}
			}
		}
	case []any:
		for _, item := range current {
			if data, contentType, ok := findBase64Image(item); ok {
				return data, contentType, true
			}
		}
	case map[string]any:
		for _, key := range []string{"inlineData", "inline_data"} {
			if inline, ok := current[key].(map[string]any); ok {
				encoded := stringValue(inline["data"])
				contentType := stringValue(inline["mimeType"])
				if contentType == "" {
					contentType = stringValue(inline["mime_type"])
				}
				if encoded != "" && strings.HasPrefix(contentType, "image/") {
					data, err := base64.StdEncoding.DecodeString(encoded)
					if err == nil {
						return data, contentType, true
					}
				}
			}
		}
		if encoded := stringValue(current["b64_json"]); encoded != "" {
			contentType := stringValue(current["media_type"])
			if contentType == "" {
				contentType = stringValue(current["mime_type"])
			}
			if contentType == "" {
				contentType = "image/png"
			}
			data, err := base64.StdEncoding.DecodeString(encoded)
			if err == nil {
				return data, contentType, true
			}
		}
		for _, item := range current {
			if data, contentType, ok := findBase64Image(item); ok {
				return data, contentType, true
			}
		}
	}
	return nil, "", false
}

func firstImageFromZip(raw []byte) ([]byte, string, error) {
	reader, err := zip.NewReader(bytes.NewReader(raw), int64(len(raw)))
	if err != nil {
		return nil, "", fmt.Errorf("解析 NovelAI 图片包失败: %w", err)
	}
	for _, file := range reader.File {
		ext := strings.ToLower(filepath.Ext(file.Name))
		if ext != ".png" && ext != ".jpg" && ext != ".jpeg" && ext != ".webp" {
			continue
		}
		stream, err := file.Open()
		if err != nil {
			continue
		}
		imageBytes, readErr := io.ReadAll(io.LimitReader(stream, 24<<20))
		stream.Close()
		if readErr != nil {
			return nil, "", readErr
		}
		contentType := mime.TypeByExtension(ext)
		if contentType == "" {
			contentType = http.DetectContentType(imageBytes)
		}
		contentType = strings.Split(contentType, ";")[0]
		return imageBytes, contentType, nil
	}
	return nil, "", errors.New("NovelAI 图片包中没有图片")
}

func parseSize(size string) (int, int) {
	normalized := strings.ToLower(strings.TrimSpace(size))
	switch normalized {
	case "1k":
		return 1024, 1024
	case "2k":
		return 2048, 2048
	case "4k":
		return 4096, 4096
	}
	normalized = strings.ReplaceAll(normalized, "*", "x")
	parts := strings.SplitN(normalized, "x", 2)
	if len(parts) == 2 {
		width, widthErr := strconv.Atoi(strings.TrimSpace(parts[0]))
		height, heightErr := strconv.Atoi(strings.TrimSpace(parts[1]))
		if widthErr == nil && heightErr == nil && width > 0 && height > 0 {
			return width, height
		}
	}
	return 1024, 1024
}

// arkImageSize preserves the requested aspect ratio while ensuring the image
// meets Ark's documented minimum image area of 3,686,400 pixels.
func arkImageSize(size string) string {
	width, height := parseSize(size)
	if width*height >= 3686400 {
		return size
	}
	type candidate struct {
		width  int
		height int
	}
	candidates := []candidate{
		{2048, 2048}, {2304, 1728}, {1728, 2304}, {2560, 1440},
		{1440, 2560}, {2496, 1664}, {1664, 2496}, {3024, 1296},
	}
	wantRatio := float64(width) / float64(height)
	best := candidates[0]
	bestDelta := absoluteFloat(wantRatio - float64(best.width)/float64(best.height))
	for _, option := range candidates[1:] {
		delta := absoluteFloat(wantRatio - float64(option.width)/float64(option.height))
		if delta < bestDelta {
			best, bestDelta = option, delta
		}
	}
	return fmt.Sprintf("%dx%d", best.width, best.height)
}

func absoluteFloat(value float64) float64 {
	if value < 0 {
		return -value
	}
	return value
}

func aspectRatio(size string) string {
	width, height := parseSize(size)
	divisor := greatestCommonDivisor(width, height)
	return fmt.Sprintf("%d:%d", width/divisor, height/divisor)
}

func greatestCommonDivisor(a, b int) int {
	for b != 0 {
		a, b = b, a%b
	}
	if a < 1 {
		return 1
	}
	return a
}

func resolutionTier(size string) string {
	width, height := parseSize(size)
	longest := max(width, height)
	switch {
	case longest >= 3072:
		return "4K"
	case longest >= 1536:
		return "2K"
	default:
		return "1K"
	}
}
