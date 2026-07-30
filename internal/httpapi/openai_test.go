package httpapi

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"

	"github.com/waslesy/lumina-mcp/internal/domain"
	"github.com/waslesy/lumina-mcp/internal/generate"
	"github.com/waslesy/lumina-mcp/internal/store"
)

func TestRemoteImageAsBase64(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "image/png")
		_, _ = w.Write([]byte("png-bytes"))
	}))
	defer server.Close()
	r := httptest.NewRequest(http.MethodGet, "/", nil)
	got, err := remoteImageAsBase64(r, server.URL)
	if err != nil {
		t.Fatal(err)
	}
	if got.B64JSON != "cG5nLWJ5dGVz" {
		t.Fatalf("unexpected base64 %q", got.B64JSON)
	}
}

func TestRemoteImageAsBase64RejectsOversizeAndNonImage(t *testing.T) {
	for name, handler := range map[string]http.HandlerFunc{
		"oversize": func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "image/png")
			_, _ = io.Copy(w, bytes.NewReader(bytes.Repeat([]byte{'x'}, int(maxRemoteImageBytes+1))))
		},
		"non-image": func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/plain")
			_, _ = w.Write([]byte("not image"))
		},
	} {
		t.Run(name, func(t *testing.T) {
			server := httptest.NewServer(handler)
			defer server.Close()
			_, err := remoteImageAsBase64(httptest.NewRequest(http.MethodGet, "/", nil), server.URL)
			if err == nil {
				t.Fatal("expected rejection")
			}
		})
	}
}

func TestRemoteImageAsBase64DownloadFailure(t *testing.T) {
	_, err := remoteImageAsBase64(httptest.NewRequest(http.MethodGet, "/", nil), "http://127.0.0.1:1/image.png")
	if err == nil {
		t.Fatal("expected download failure")
	}
}

func TestOpenAIModelsListsEveryConfiguredModel(t *testing.T) {
	database := openTestStore(t)
	createTestProvider(t, database, "UpstreamA", "https://example.test/v1", []string{
		"Qwen-Image", "strange/model:name", "qwen2.5-coder-instruct",
	})

	mux := http.NewServeMux()
	New(database, generate.New(database), "local-secret").Register(mux)
	request := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	request.Header.Set("Authorization", "Bearer local-secret")
	response := httptest.NewRecorder()
	mux.ServeHTTP(response, request)

	if response.Code != http.StatusOK {
		t.Fatalf("status = %d, body = %s", response.Code, response.Body.String())
	}
	var payload struct {
		Object string        `json:"object"`
		Data   []openAIModel `json:"data"`
	}
	if err := json.Unmarshal(response.Body.Bytes(), &payload); err != nil {
		t.Fatal(err)
	}
	if payload.Object != "list" || len(payload.Data) != 3 {
		t.Fatalf("unexpected response: %+v", payload)
	}
	if payload.Data[1].ID != "UpstreamA/strange/model:name" || payload.Data[2].ID != "UpstreamA/qwen2.5-coder-instruct" {
		t.Fatalf("models were filtered or changed: %+v", payload.Data)
	}

	retrieve := httptest.NewRequest(http.MethodGet, "/v1/models/UpstreamA%2Fstrange%2Fmodel:name", nil)
	retrieve.Header.Set("Authorization", "Bearer local-secret")
	retrieveResponse := httptest.NewRecorder()
	mux.ServeHTTP(retrieveResponse, retrieve)
	if retrieveResponse.Code != http.StatusOK {
		t.Fatalf("retrieve status = %d, body = %s", retrieveResponse.Code, retrieveResponse.Body.String())
	}
}

func TestOpenAIImageGenerationUsesConfiguredProvider(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/images/generations" {
			t.Fatalf("upstream path = %q", r.URL.Path)
		}
		if r.Header.Get("Authorization") != "Bearer upstream-secret" {
			t.Fatalf("unexpected upstream authorization")
		}
		var input map[string]any
		if err := json.NewDecoder(r.Body).Decode(&input); err != nil {
			t.Fatal(err)
		}
		if input["model"] != "strange/model:name" || input["response_format"] != "url" {
			t.Fatalf("unexpected upstream input: %#v", input)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":[{"url":"https://images.example/result.png"}]}`))
	}))
	defer upstream.Close()

	database := openTestStore(t)
	createTestProvider(t, database, "UpstreamA", upstream.URL, []string{"strange/model:name"})

	mux := http.NewServeMux()
	New(database, generate.New(database), "local-secret").Register(mux)
	request := httptest.NewRequest(
		http.MethodPost,
		"/v1/images/generations",
		strings.NewReader(`{"model":"UpstreamA/strange/model:name","prompt":"a luminous city","size":"1024x1024"}`),
	)
	request.Header.Set("Authorization", "Bearer local-secret")
	request.Header.Set("Content-Type", "application/json")
	response := httptest.NewRecorder()
	mux.ServeHTTP(response, request)

	if response.Code != http.StatusOK {
		t.Fatalf("status = %d, body = %s", response.Code, response.Body.String())
	}
	var payload struct {
		Data []openAIImageData `json:"data"`
	}
	if err := json.Unmarshal(response.Body.Bytes(), &payload); err != nil {
		t.Fatal(err)
	}
	if len(payload.Data) != 1 || payload.Data[0].URL != "https://images.example/result.png" {
		t.Fatalf("unexpected response: %+v", payload)
	}
}

func TestOpenAIRejectsInvalidKey(t *testing.T) {
	database := openTestStore(t)
	mux := http.NewServeMux()
	New(database, generate.New(database), "local-secret").Register(mux)
	response := httptest.NewRecorder()
	mux.ServeHTTP(response, httptest.NewRequest(http.MethodGet, "/v1/models", nil))

	if response.Code != http.StatusUnauthorized {
		t.Fatalf("status = %d, want %d", response.Code, http.StatusUnauthorized)
	}
	var payload struct {
		Error map[string]any `json:"error"`
	}
	if err := json.Unmarshal(response.Body.Bytes(), &payload); err != nil {
		t.Fatal(err)
	}
	if payload.Error["code"] != "invalid_api_key" {
		t.Fatalf("unexpected error: %+v", payload.Error)
	}
}

func TestFormatOpenAIBase64Image(t *testing.T) {
	image, err := formatOpenAIImage("data:image/png;base64,YWJj", "b64_json")
	if err != nil {
		t.Fatal(err)
	}
	if image.B64JSON != "YWJj" || image.URL != "" {
		t.Fatalf("unexpected image: %+v", image)
	}
}

func openTestStore(t *testing.T) *store.Store {
	t.Helper()
	database, err := store.Open(filepath.Join(t.TempDir(), "lumina-test.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = database.Close() })
	return database
}

func createTestProvider(t *testing.T, database *store.Store, name, baseURL string, models []string) {
	t.Helper()
	active := true
	_, err := database.CreateProvider(t.Context(), domain.Provider{
		Name: name, ProviderType: "openai", BaseURL: baseURL, APIKey: "upstream-secret",
		QuotaLimit: 100, IsActive: active, Models: models,
	})
	if err != nil {
		t.Fatal(err)
	}
}
