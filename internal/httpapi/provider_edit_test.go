package httpapi

import (
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/waslesy/lumina-mcp/internal/domain"
	"github.com/waslesy/lumina-mcp/internal/generate"
)

func TestProviderEditWithoutModelsPreservesModelState(t *testing.T) {
	db := openTestStore(t)
	p, err := db.CreateProvider(t.Context(), domain.Provider{Name: "Provider", ProviderType: "openai", BaseURL: "https://example.test", IsActive: true, Models: []string{"one", "two"}})
	if err != nil {
		t.Fatal(err)
	}
	models, _ := db.ListModels(t.Context())
	if err = db.UpdateModel(t.Context(), models[0].ID, nil, false); err != nil {
		t.Fatal(err)
	}
	mux := http.NewServeMux()
	New(db, generate.New(db), "secret").Register(mux)
	r := httptest.NewRequest(http.MethodPut, "/api/providers/"+strconv.FormatInt(p.ID, 10), strings.NewReader(`{"name":"Provider","provider_type":"openai","base_url":"https://changed.test","api_key":"changed","is_active":true}`))
	r.Header.Set("Authorization", "Bearer secret")
	r.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	mux.ServeHTTP(w, r)
	if w.Code != http.StatusOK {
		t.Fatalf("status=%d body=%s", w.Code, w.Body.String())
	}
	record, err := db.GetModelByRecordID(t.Context(), models[0].ID)
	if err != nil || record.Enabled {
		t.Fatalf("disabled state changed: %+v %v", record, err)
	}
}

func TestProviderUIEditDoesNotRestoreDeletedModels(t *testing.T) {
	db := openTestStore(t)
	p, err := db.CreateProvider(t.Context(), domain.Provider{Name: "Provider", ProviderType: "openai", BaseURL: "https://example.test", APIKey: "old", IsActive: true, Models: []string{"one"}})
	if err != nil {
		t.Fatal(err)
	}
	mux := http.NewServeMux()
	New(db, generate.New(db), "secret").Register(mux)
	model, err := db.ListModels(t.Context())
	if err != nil || len(model) != 1 {
		t.Fatalf("models=%+v err=%v", model, err)
	}
	deleteRequest := httptest.NewRequest(http.MethodDelete, "/api/models/"+strconv.FormatInt(model[0].ID, 10), nil)
	deleteRequest.Header.Set("Authorization", "Bearer secret")
	deleteResponse := httptest.NewRecorder()
	mux.ServeHTTP(deleteResponse, deleteRequest)
	if deleteResponse.Code != http.StatusOK {
		t.Fatalf("delete=%d %s", deleteResponse.Code, deleteResponse.Body.String())
	}

	provider, err := db.GetProvider(t.Context(), p.ID)
	if err != nil || len(provider.Models) != 1 || provider.Models[0] != "one" {
		t.Fatalf("legacy models=%+v err=%v", provider.Models, err)
	}
	// This is the old UI payload: it carries the stale legacy models list while
	// the user only intended to update configuration. The backend must ignore it.
	editRequest := httptest.NewRequest(http.MethodPut, "/api/providers/"+strconv.FormatInt(p.ID, 10), strings.NewReader(`{"name":"Provider","provider_type":"openai","base_url":"https://changed.test","api_key":"new","is_active":true,"models":["one"]}`))
	editRequest.Header.Set("Authorization", "Bearer secret")
	editRequest.Header.Set("Content-Type", "application/json")
	editResponse := httptest.NewRecorder()
	mux.ServeHTTP(editResponse, editRequest)
	if editResponse.Code != http.StatusOK {
		t.Fatalf("edit=%d %s", editResponse.Code, editResponse.Body.String())
	}
	record, err := db.GetModelByRecordID(t.Context(), model[0].ID)
	if err != nil || record.DeletedAt == nil {
		t.Fatalf("deleted model restored: %+v err=%v", record, err)
	}
	openAIRequest := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	openAIRequest.Header.Set("Authorization", "Bearer secret")
	openAIResponse := httptest.NewRecorder()
	mux.ServeHTTP(openAIResponse, openAIRequest)
	if openAIResponse.Code != http.StatusOK || strings.Contains(openAIResponse.Body.String(), "Provider/one") {
		t.Fatalf("OpenAI models=%d %s", openAIResponse.Code, openAIResponse.Body.String())
	}
	if _, _, err := db.ResolveModel(t.Context(), "Provider/one"); err == nil {
		t.Fatal("deleted model still routes through shared MCP/OpenAI resolver")
	}
	restoreRequest := httptest.NewRequest(http.MethodPost, "/api/models/"+strconv.FormatInt(model[0].ID, 10)+"/restore", nil)
	restoreRequest.Header.Set("Authorization", "Bearer secret")
	restoreResponse := httptest.NewRecorder()
	mux.ServeHTTP(restoreResponse, restoreRequest)
	if restoreResponse.Code != http.StatusOK {
		t.Fatalf("restore=%d %s", restoreResponse.Code, restoreResponse.Body.String())
	}
	if _, _, err := db.ResolveModel(t.Context(), "Provider/one"); err != nil {
		t.Fatalf("explicit restore did not restore routing: %v", err)
	}
}

func TestProviderEditPayloadOmitsLegacyModels(t *testing.T) {
	path := filepath.Join("..", "..", "static", "js", "app.js")
	source, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(source), "models: state.models,") {
		t.Fatal("provider save payload still always contains legacy models")
	}
}
