package generate

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"testing"

	"github.com/waslesy/lumina-mcp/internal/domain"
	"github.com/waslesy/lumina-mcp/internal/store"
)

func TestGenerateProviderIDRoutesSameModelToSelectedProvider(t *testing.T) {
	seen := make(chan string, 2)
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var in map[string]any
		_ = json.NewDecoder(r.Body).Decode(&in)
		seen <- in["model"].(string)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":[{"url":"https://example.test/image.png"}]}`))
	}))
	defer upstream.Close()
	db, err := store.Open(filepath.Join(t.TempDir(), "route.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	a, err := db.CreateProvider(t.Context(), domain.Provider{Name: "A", ProviderType: "openai", BaseURL: upstream.URL, APIKey: "a", IsActive: true, Models: []string{"same"}})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.CreateProvider(t.Context(), domain.Provider{Name: "B", ProviderType: "openai", BaseURL: upstream.URL, APIKey: "b", IsActive: true, Models: []string{"same"}}); err != nil {
		t.Fatal(err)
	}
	s := New(db)
	if _, err := s.Generate(t.Context(), domain.GenerateInput{Prompt: "x", Model: "b/same", ProviderID: &a.ID}); err == nil {
		t.Fatal("expected provider/channel conflict")
	}
	if _, err := s.Generate(t.Context(), domain.GenerateInput{Prompt: "x", Model: "same", ProviderID: &a.ID}); err != nil {
		t.Fatal(err)
	}
	if got := <-seen; got != "same" {
		t.Fatalf("upstream model=%q", got)
	}
	missing := int64(9999)
	if _, err := s.Generate(t.Context(), domain.GenerateInput{Prompt: "x", Model: "same", ProviderID: &missing}); err == nil {
		t.Fatal("expected missing provider error")
	}
	if err := db.DeleteProvider(t.Context(), a.ID); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Generate(t.Context(), domain.GenerateInput{Prompt: "x", Model: "same", ProviderID: &a.ID}); err == nil {
		t.Fatal("expected deleted provider error")
	}
}
