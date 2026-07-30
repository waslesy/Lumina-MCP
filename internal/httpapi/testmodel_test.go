package httpapi

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/waslesy/lumina-mcp/internal/generate"
)

func TestModelTestAcceptsBlankKeyAndDoesNotMatchSavedModels(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if got := r.Header.Get("Authorization"); got != "" {
			t.Fatalf("authorization = %q, want no header", got)
		}
		var payload map[string]any
		if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
			t.Fatal(err)
		}
		if payload["model"] != "not-saved-anywhere" {
			t.Fatalf("model = %#v", payload["model"])
		}
		_, _ = w.Write([]byte(`{"data":[{"b64_json":"aW1hZ2U=","media_type":"image/png"}]}`))
	}))
	defer upstream.Close()

	api := New(nil, generate.New(nil), "local-secret")
	mux := http.NewServeMux()
	api.Register(mux)
	body := []byte(`{"base_url":"` + upstream.URL + `/v1","provider_type":"pollinations","model":"not-saved-anywhere"}`)
	request := httptest.NewRequest(http.MethodPost, "/api/providers/test", bytes.NewReader(body))
	request.Header.Set("Authorization", "Bearer local-secret")
	response := httptest.NewRecorder()
	mux.ServeHTTP(response, request)

	if response.Code != http.StatusOK {
		t.Fatalf("status = %d, body = %s", response.Code, response.Body.String())
	}
	var result struct {
		URL      string `json:"url"`
		Model    string `json:"model"`
		Size     string `json:"size"`
		Provider string `json:"provider"`
	}
	if err := json.NewDecoder(response.Body).Decode(&result); err != nil {
		t.Fatal(err)
	}
	if result.URL == "" || result.Model != "not-saved-anywhere" || result.Size != "1024x1024" || result.Provider != "pollinations" {
		t.Fatalf("unexpected result: %#v", result)
	}
}
