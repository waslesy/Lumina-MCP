package httpapi

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"

	"github.com/waslesy/lumina-mcp/internal/domain"
	"github.com/waslesy/lumina-mcp/internal/generate"
)

func TestProviderDuplicateConfigurationReturnsConflict(t *testing.T) {
	db := openTestStore(t)
	mux := http.NewServeMux()
	New(db, generate.New(db), "secret").Register(mux)
	body := `{"name":"One","provider_type":"openai","base_url":"https://example.test","models":["m"]}`
	post := func(b string) *httptest.ResponseRecorder {
		r := httptest.NewRequest(http.MethodPost, "/api/providers", strings.NewReader(b))
		r.Header.Set("Authorization", "Bearer secret")
		r.Header.Set("Content-Type", "application/json")
		w := httptest.NewRecorder()
		mux.ServeHTTP(w, r)
		return w
	}
	if w := post(body); w.Code != http.StatusCreated {
		t.Fatalf("first create=%d %s", w.Code, w.Body.String())
	}
	if w := post(`{"name":"one","provider_type":"openai","base_url":"https://example.test","models":["m"]}`); w.Code != http.StatusConflict {
		t.Fatalf("duplicate name=%d", w.Code)
	}
	if w := post(`{"name":"Three","provider_type":"openai","base_url":"https://example.test","models":["m"]}`); w.Code != http.StatusCreated {
		t.Fatalf("second provider=%d body=%s", w.Code, w.Body.String())
	}
	r := httptest.NewRequest(http.MethodPut, "/api/providers/1", strings.NewReader(`{"name":"Three","provider_type":"openai","base_url":"https://example.test","models":["m"]}`))
	r.Header.Set("Authorization", "Bearer secret")
	r.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	mux.ServeHTTP(w, r)
	if w.Code != http.StatusConflict {
		t.Fatalf("update duplicate=%d body=%s", w.Code, w.Body.String())
	}
}

func TestProviderNameUnicodeCaseConflictReturns409(t *testing.T) {
	db := openTestStore(t)
	mux := http.NewServeMux()
	New(db, generate.New(db), "secret").Register(mux)
	post := func(name string) int {
		r := httptest.NewRequest(http.MethodPost, "/api/providers", strings.NewReader(`{"name":"`+name+`","provider_type":"openai","base_url":"https://example.test","models":["m"]}`))
		r.Header.Set("Authorization", "Bearer secret")
		r.Header.Set("Content-Type", "application/json")
		w := httptest.NewRecorder()
		mux.ServeHTTP(w, r)
		return w.Code
	}
	for _, pair := range [][2]string{{"One", "one"}, {"Ä", "ä"}, {"Ö", "ö"}, {"中文渠道", "中文渠道"}} {
		if got := post(pair[0]); got != http.StatusCreated {
			t.Fatalf("first create %q=%d", pair[0], got)
		}
		if got := post(pair[1]); got != http.StatusConflict {
			t.Fatalf("duplicate create %q/%q=%d, want 409", pair[0], pair[1], got)
		}
	}

	if got := post("RenameSource"); got != http.StatusCreated {
		t.Fatalf("source create=%d", got)
	}
	if got := post("RenameTarget"); got != http.StatusCreated {
		t.Fatalf("target create=%d", got)
	}
	r := httptest.NewRequest(http.MethodPut, "/api/providers/5", strings.NewReader(`{"name":"renametarget","provider_type":"openai","base_url":"https://example.test","models":["m"]}`))
	r.Header.Set("Authorization", "Bearer secret")
	r.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	mux.ServeHTTP(w, r)
	if w.Code != http.StatusConflict {
		t.Fatalf("case-variant update=%d body=%s", w.Code, w.Body.String())
	}
	// A provider may preserve its own identity while changing only case.
	r = httptest.NewRequest(http.MethodPut, "/api/providers/4", strings.NewReader(`{"name":"中文渠道","provider_type":"openai","base_url":"https://example.test","models":["m"]}`))
	r.Header.Set("Authorization", "Bearer secret")
	r.Header.Set("Content-Type", "application/json")
	w = httptest.NewRecorder()
	mux.ServeHTTP(w, r)
	if w.Code != http.StatusOK {
		t.Fatalf("same-provider update=%d body=%s", w.Code, w.Body.String())
	}
}

func TestProviderNameAllowsChineseButRejectsWhitespaceAndSlashes(t *testing.T) {
	db := openTestStore(t)
	mux := http.NewServeMux()
	New(db, generate.New(db), "secret").Register(mux)
	post := func(name string) int {
		r := httptest.NewRequest(http.MethodPost, "/api/providers", strings.NewReader(`{"name":"`+name+`","provider_type":"openai","base_url":"https://example.test","models":["m"]}`))
		r.Header.Set("Authorization", "Bearer secret")
		r.Header.Set("Content-Type", "application/json")
		w := httptest.NewRecorder()
		mux.ServeHTTP(w, r)
		return w.Code
	}
	if got := post("阿里云"); got != http.StatusCreated {
		t.Fatalf("Chinese name status=%d", got)
	}
	for _, name := range []string{"阿 里云", "阿/里云", "阿\\里云"} {
		if got := post(name); got != http.StatusBadRequest {
			t.Fatalf("invalid name %q status=%d", name, got)
		}
	}
}

func TestCreateDisabledModelReturnsPersistedRecord(t *testing.T) {
	db := openTestStore(t)
	p, err := db.CreateProvider(t.Context(), domain.Provider{Name: "Provider", ProviderType: "openai", BaseURL: "https://example.test", IsActive: true})
	if err != nil {
		t.Fatal(err)
	}
	mux := http.NewServeMux()
	New(db, generate.New(db), "secret").Register(mux)
	r := httptest.NewRequest(http.MethodPost, "/api/providers/"+strconv.FormatInt(p.ID, 10)+"/models", strings.NewReader(`{"model_id":"disabled","enabled":false}`))
	r.Header.Set("Authorization", "Bearer secret")
	r.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	mux.ServeHTTP(w, r)
	if w.Code != http.StatusCreated {
		t.Fatalf("status=%d body=%s", w.Code, w.Body.String())
	}
	var got domain.Model
	if err := json.Unmarshal(w.Body.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	if got.ID == 0 || got.Enabled || got.Available {
		t.Fatalf("created model=%+v", got)
	}
	if _, _, err := db.ResolveModel(t.Context(), "Provider/disabled"); err == nil {
		t.Fatal("disabled model entered routing")
	}
}

func TestCreateModelForDeletedProviderAndMissingModelUpdatesReturnNotFound(t *testing.T) {
	db := openTestStore(t)
	p, err := db.CreateProvider(t.Context(), domain.Provider{Name: "Provider", ProviderType: "openai", BaseURL: "https://example.test", IsActive: true})
	if err != nil {
		t.Fatal(err)
	}
	if err = db.DeleteProvider(t.Context(), p.ID); err != nil {
		t.Fatal(err)
	}
	mux := http.NewServeMux()
	New(db, generate.New(db), "secret").Register(mux)
	call := func(method, path, body string) int {
		r := httptest.NewRequest(method, path, strings.NewReader(body))
		r.Header.Set("Authorization", "Bearer secret")
		r.Header.Set("Content-Type", "application/json")
		w := httptest.NewRecorder()
		mux.ServeHTTP(w, r)
		return w.Code
	}
	if got := call(http.MethodPost, "/api/providers/"+strconv.FormatInt(p.ID, 10)+"/models", `{"model_id":"x"}`); got != http.StatusNotFound {
		t.Fatalf("deleted provider status=%d", got)
	}
	if got := call(http.MethodPost, "/api/providers/999/models", `{"model_id":"x"}`); got != http.StatusNotFound {
		t.Fatalf("missing provider status=%d", got)
	}
	if models, err := db.ListModels(t.Context()); err != nil || len(models) != 0 {
		t.Fatalf("unexpected persisted models: %v %+v", err, models)
	}
	if got := call(http.MethodPut, "/api/models/999", `{"enabled":true}`); got != http.StatusNotFound {
		t.Fatalf("missing update status=%d", got)
	}
	if got := call(http.MethodPost, "/api/models/999/restore", ``); got != http.StatusNotFound {
		t.Fatalf("missing restore status=%d", got)
	}
}

func TestUpdateMissingModelReturnsNotFound(t *testing.T) {
	TestCreateModelForDeletedProviderAndMissingModelUpdatesReturnNotFound(t)
}
func TestRestoreMissingModelReturnsNotFound(t *testing.T) {
	TestCreateModelForDeletedProviderAndMissingModelUpdatesReturnNotFound(t)
}
