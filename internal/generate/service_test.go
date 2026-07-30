package generate

import (
	"archive/zip"
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/waslesy/lumina-mcp/internal/domain"
)

func TestNormalizeBaseURL(t *testing.T) {
	got, err := NormalizeBaseURL("api.gitee.com", "gitee")
	if err != nil {
		t.Fatal(err)
	}
	if got != "https://ai.gitee.com/v1" {
		t.Fatalf("got %q", got)
	}
}

func TestNewAPIRequiresExplicitBaseURL(t *testing.T) {
	if _, err := NormalizeBaseURL("", "newapi"); err == nil || err.Error() != "New API 请自行填写渠道商提供的 API Base URL" {
		t.Fatalf("unexpected error: %v", err)
	}
}

func TestGenerateRequiresModelID(t *testing.T) {
	service := &Service{}
	_, err := service.Generate(t.Context(), domain.GenerateInput{Prompt: "a cat"})
	if err == nil || err.Error() != "model ID 不能为空" {
		t.Fatalf("unexpected error: %v", err)
	}
}

func TestSelectProviderByModelCaseInsensitive(t *testing.T) {
	providers := []domain.Provider{
		{ID: 1, ProviderType: "openai", Models: []string{"dall-e-3"}},
		{ID: 2, ProviderType: "gitee", Models: []string{"FLUX.1-dev"}},
	}
	p, model, err := selectProvider(providers, nil, "flux.1-DEV")
	if err != nil {
		t.Fatal(err)
	}
	if p.ID != 2 || model != "FLUX.1-dev" {
		t.Fatalf("selected provider=%d model=%q", p.ID, model)
	}
}

func TestSelectProviderRejectsUnknownModel(t *testing.T) {
	providers := []domain.Provider{
		{ID: 1, ProviderType: "openai", Models: []string{"dall-e-3"}},
	}
	if _, _, err := selectProvider(providers, nil, "unknown-model"); err == nil {
		t.Fatal("expected an error for an unknown model")
	}
}

func TestFetchModelsReturnsAllUniqueModels(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/models" {
			t.Fatalf("path = %q, want /models", r.URL.Path)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":[{"id":"Qwen-Image"},{"id":"qwen2.5-coder-instruct"},{"id":"Qwen-Image"},{"id":"  unusual/model:name  "}]}`))
	}))
	defer upstream.Close()

	service := &Service{client: upstream.Client()}
	models, err := service.FetchModels(t.Context(), upstream.URL, "secret", "openai")
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"Qwen-Image", "qwen2.5-coder-instruct", "unusual/model:name"}
	if len(models) != len(want) {
		t.Fatalf("models = %#v, want %#v", models, want)
	}
	for i := range want {
		if models[i] != want[i] {
			t.Fatalf("models = %#v, want %#v", models, want)
		}
	}
}

func TestFetchModelsUsesBuiltInCatalog(t *testing.T) {
	service := &Service{}
	models, err := service.FetchModels(t.Context(), "", "unused", "gemini")
	if err != nil {
		t.Fatal(err)
	}
	if len(models) < 4 || models[0] != "gemini-3.1-flash-lite-image" {
		t.Fatalf("models = %#v", models)
	}
}

func TestArkImageSizeMeetsMinimumAreaAndPreservesAspect(t *testing.T) {
	tests := map[string]string{
		"1024x1024": "2048x2048",
		"1280x720":  "2560x1440",
		"768x1024":  "1728x2304",
		"4K":        "4K",
	}
	for input, want := range tests {
		if got := arkImageSize(input); got != want {
			t.Errorf("arkImageSize(%q) = %q, want %q", input, got, want)
		}
	}
}

func TestSiliconFlowMapsImageSizeAndResponse(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/images/generations" {
			t.Fatalf("path = %q", r.URL.Path)
		}
		if r.Header.Get("Authorization") != "Bearer secret" {
			t.Fatalf("authorization = %q", r.Header.Get("Authorization"))
		}
		var payload map[string]any
		if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
			t.Fatal(err)
		}
		if payload["image_size"] != "1280x768" {
			t.Fatalf("image_size = %#v", payload["image_size"])
		}
		if _, exists := payload["size"]; exists {
			t.Fatal("unexpected size field")
		}
		if _, exists := payload["response_format"]; exists {
			t.Fatal("unexpected response_format field")
		}
		_, _ = io.WriteString(w, `{"images":[{"url":"https://images.example/result.png"}]}`)
	}))
	defer upstream.Close()

	service := &Service{client: upstream.Client()}
	got, err := service.generateWithProvider(t.Context(), domain.Provider{
		ProviderType: "siliconflow", BaseURL: upstream.URL, APIKey: "secret",
	}, "prompt", "Qwen/Qwen-Image", "1280x768", "url")
	if err != nil {
		t.Fatal(err)
	}
	if got != "https://images.example/result.png" {
		t.Fatalf("got %q", got)
	}
}

func TestOpenAIGPTImageUsesDocumentedBase64Response(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var payload map[string]any
		if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
			t.Fatal(err)
		}
		if _, exists := payload["response_format"]; exists {
			t.Fatal("GPT Image request should not send response_format")
		}
		_, _ = io.WriteString(w, `{"data":[{"b64_json":"aW1hZ2U="}]}`)
	}))
	defer upstream.Close()

	service := &Service{client: upstream.Client()}
	got, err := service.generateWithProvider(t.Context(), domain.Provider{
		ProviderType: "openai", BaseURL: upstream.URL, APIKey: "secret",
	}, "prompt", "gpt-image-2", "1024x1024", "url")
	if err != nil {
		t.Fatal(err)
	}
	assertCachedImage(t, service, got, "image/png", []byte("image"))
}

func TestGiteeUsesFailoverAndCachesBase64(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("X-Failover-Enabled") != "true" {
			t.Fatalf("X-Failover-Enabled = %q", r.Header.Get("X-Failover-Enabled"))
		}
		var payload map[string]any
		if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
			t.Fatal(err)
		}
		if payload["response_format"] != "b64_json" || payload["n"] != float64(1) {
			t.Fatalf("payload = %#v", payload)
		}
		_, _ = io.WriteString(w, `{"data":[{"b64_json":"aW1hZ2U="}]}`)
	}))
	defer upstream.Close()

	service := &Service{client: upstream.Client()}
	got, err := service.generateWithProvider(t.Context(), domain.Provider{
		ProviderType: "gitee", BaseURL: upstream.URL, APIKey: "secret",
	}, "prompt", "Kolors", "1024x1024", "url")
	if err != nil {
		t.Fatal(err)
	}
	assertCachedImage(t, service, got, "image/png", []byte("image"))
}

func TestTogetherMapsWidthAndHeight(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var payload map[string]any
		if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
			t.Fatal(err)
		}
		if payload["width"] != float64(768) || payload["height"] != float64(1024) {
			t.Fatalf("dimensions = %#v x %#v", payload["width"], payload["height"])
		}
		_, _ = io.WriteString(w, `{"data":[{"url":"https://images.example/together.jpg"}]}`)
	}))
	defer upstream.Close()

	service := &Service{client: upstream.Client()}
	got, err := service.generateWithProvider(t.Context(), domain.Provider{
		ProviderType: "together", BaseURL: upstream.URL, APIKey: "secret",
	}, "prompt", "black-forest-labs/FLUX.1-schnell", "768x1024", "")
	if err != nil {
		t.Fatal(err)
	}
	if got != "https://images.example/together.jpg" {
		t.Fatalf("got %q", got)
	}
}

func TestPollinationsUsesOpenAIEndpointAndCachesBase64(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/images/generations" {
			t.Fatalf("path = %q", r.URL.Path)
		}
		if r.Header.Get("Authorization") != "Bearer pollinations-secret" {
			t.Fatalf("authorization = %q", r.Header.Get("Authorization"))
		}
		var payload map[string]any
		if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
			t.Fatal(err)
		}
		if payload["response_format"] != "b64_json" {
			t.Fatalf("response_format = %#v", payload["response_format"])
		}
		_, _ = io.WriteString(w, `{"data":[{"b64_json":"aW1hZ2U=","media_type":"image/png"}]}`)
	}))
	defer upstream.Close()

	service := &Service{client: upstream.Client()}
	got, err := service.generateWithProvider(t.Context(), domain.Provider{
		ProviderType: "pollinations", BaseURL: upstream.URL + "/v1", APIKey: "pollinations-secret",
	}, "prompt", "flux", "1024x1024", "url")
	if err != nil {
		t.Fatal(err)
	}
	assertCachedImage(t, service, got, "image/png", []byte("image"))
}

func TestOpenRouterUsesDedicatedImageEndpoint(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/images" {
			t.Fatalf("path = %q, want /images", r.URL.Path)
		}
		var payload map[string]any
		if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
			t.Fatal(err)
		}
		if _, exists := payload["response_format"]; exists {
			t.Fatal("OpenRouter dedicated image API does not accept response_format")
		}
		_, _ = io.WriteString(w, `{"data":[{"b64_json":"aW1hZ2U="}]}`)
	}))
	defer upstream.Close()

	service := &Service{client: upstream.Client()}
	got, err := service.generateWithProvider(t.Context(), domain.Provider{
		ProviderType: "openrouter", BaseURL: upstream.URL, APIKey: "secret",
	}, "prompt", "google/gemini-image", "1024x1024", "url")
	if err != nil {
		t.Fatal(err)
	}
	assertCachedImage(t, service, got, "image/png", []byte("image"))
}

func TestGeminiUsesAPIKeyAndExtractsInlineImage(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/models/gemini-3.1-flash-image:generateContent" {
			t.Fatalf("path = %q", r.URL.Path)
		}
		if r.Header.Get("x-goog-api-key") != "gemini-secret" {
			t.Fatalf("x-goog-api-key = %q", r.Header.Get("x-goog-api-key"))
		}
		_, _ = io.WriteString(w, `{"candidates":[{"content":{"parts":[{"inlineData":{"mimeType":"image/webp","data":"aW1hZ2U="}}]}}]}`)
	}))
	defer upstream.Close()

	service := &Service{client: upstream.Client()}
	got, err := service.generateWithProvider(t.Context(), domain.Provider{
		ProviderType: "gemini", BaseURL: upstream.URL, APIKey: "gemini-secret",
	}, "prompt", "gemini-3.1-flash-image", "2048x2048", "")
	if err != nil {
		t.Fatal(err)
	}
	assertCachedImage(t, service, got, "image/webp", []byte("image"))
}

func TestStabilityUsesMultipartForm(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v2beta/stable-image/generate/sd3" {
			t.Fatalf("path = %q", r.URL.Path)
		}
		if err := r.ParseMultipartForm(1 << 20); err != nil {
			t.Fatal(err)
		}
		if r.FormValue("model") != "sd3.5-large" || r.FormValue("aspect_ratio") != "16:9" {
			t.Fatalf("form = %#v", r.Form)
		}
		_, _ = io.WriteString(w, `{"image":"aW1hZ2U="}`)
	}))
	defer upstream.Close()

	service := &Service{client: upstream.Client()}
	got, err := service.generateWithProvider(t.Context(), domain.Provider{
		ProviderType: "stability", BaseURL: upstream.URL, APIKey: "secret",
	}, "prompt", "sd3.5-large", "1280x720", "")
	if err != nil {
		t.Fatal(err)
	}
	assertCachedImage(t, service, got, "image/png", []byte("image"))
}

func TestHunyuanLiteUsesTokenHubEndpoint(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/lite" {
			t.Fatalf("path = %q, want /lite", r.URL.Path)
		}
		var payload map[string]any
		if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
			t.Fatal(err)
		}
		if payload["rsp_img_type"] != "url" || payload["model"] != "hy-image-lite" {
			t.Fatalf("payload = %#v", payload)
		}
		_, _ = io.WriteString(w, `{"data":[{"url":"https://images.example/hunyuan.png"}]}`)
	}))
	defer upstream.Close()

	service := &Service{client: upstream.Client()}
	got, err := service.generateWithProvider(t.Context(), domain.Provider{
		ProviderType: "hunyuan", BaseURL: upstream.URL, APIKey: "secret",
	}, "竹林", "hy-image-lite", "1024x1024", "")
	if err != nil {
		t.Fatal(err)
	}
	if got != "https://images.example/hunyuan.png" {
		t.Fatalf("got %q", got)
	}
}

func TestNovelAIExtractsImageFromZip(t *testing.T) {
	var archive bytes.Buffer
	writer := zip.NewWriter(&archive)
	file, err := writer.Create("image.png")
	if err != nil {
		t.Fatal(err)
	}
	_, _ = file.Write([]byte("\x89PNG\r\n\x1a\nfake"))
	if err := writer.Close(); err != nil {
		t.Fatal(err)
	}

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/ai/generate-image" {
			t.Fatalf("path = %q", r.URL.Path)
		}
		if !strings.HasPrefix(r.Header.Get("Authorization"), "Bearer ") {
			t.Fatal("missing bearer authorization")
		}
		w.Header().Set("Content-Type", "application/zip")
		_, _ = w.Write(archive.Bytes())
	}))
	defer upstream.Close()

	service := &Service{client: upstream.Client()}
	got, err := service.generateWithProvider(t.Context(), domain.Provider{
		ProviderType: "novelai", BaseURL: upstream.URL, APIKey: "secret",
	}, "1girl, masterpiece", "nai-diffusion-4-5-full", "1024x1024", "")
	if err != nil {
		t.Fatal(err)
	}
	assertCachedImage(t, service, got, "image/png", []byte("\x89PNG\r\n\x1a\nfake"))
}

func assertCachedImage(t *testing.T, service *Service, mediaPath, wantContentType string, want []byte) {
	t.Helper()
	if !strings.HasPrefix(mediaPath, "/media/") {
		t.Fatalf("media path = %q", mediaPath)
	}
	got, contentType, ok := service.ReadMedia(mediaPath)
	if !ok {
		t.Fatalf("cached media %q was not found", mediaPath)
	}
	if contentType != wantContentType || !bytes.Equal(got, want) {
		t.Fatalf("cached media type=%q data=%q", contentType, got)
	}
}
