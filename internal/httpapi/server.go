package httpapi

import (
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"

	"github.com/waslesy/lumina-mcp/internal/domain"
	"github.com/waslesy/lumina-mcp/internal/generate"
	"github.com/waslesy/lumina-mcp/internal/store"
)

type Server struct {
	store     *store.Store
	generator *generate.Service
	masterKey string
}

type providerView struct {
	ID               int64          `json:"id"`
	Name             string         `json:"name"`
	ProviderType     string         `json:"provider_type"`
	BaseURL          string         `json:"base_url"`
	APIKeyConfigured bool           `json:"api_key_configured"`
	QuotaUsed        int            `json:"quota_used"`
	IsActive         bool           `json:"is_active"`
	Models           []string       `json:"models"`
	ModelRecords     []domain.Model `json:"model_records"`
}

type modelPreviewInput struct {
	BaseURL      string `json:"base_url"`
	APIKey       string `json:"api_key"`
	ProviderType string `json:"provider_type"`
}

type modelTestInput struct {
	ProviderID   *int64 `json:"provider_id"`
	BaseURL      string `json:"base_url"`
	APIKey       string `json:"api_key"`
	ProviderType string `json:"provider_type"`
	Model        string `json:"model"`
	Prompt       string `json:"prompt"`
	Size         string `json:"size"`
}

func New(s *store.Store, generator *generate.Service, masterKey string) *Server {
	return &Server{store: s, generator: generator, masterKey: masterKey}
}

func (s *Server) Register(mux *http.ServeMux) {
	mux.Handle("POST /api/auth/verify", s.Authenticate(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
	})))
	mux.Handle("GET /api/providers", s.Authenticate(http.HandlerFunc(s.listProviders)))
	mux.Handle("POST /api/providers", s.Authenticate(http.HandlerFunc(s.createProvider)))
	mux.Handle("PUT /api/providers/{id}", s.Authenticate(http.HandlerFunc(s.updateProvider)))
	mux.Handle("DELETE /api/providers/{id}", s.Authenticate(http.HandlerFunc(s.deleteProvider)))
	mux.Handle("POST /api/providers/{id}/models/refresh", s.Authenticate(http.HandlerFunc(s.refreshModels)))
	mux.Handle("POST /api/providers/models/preview", s.Authenticate(http.HandlerFunc(s.previewModels)))
	mux.Handle("POST /api/providers/test", s.Authenticate(http.HandlerFunc(s.testModel)))
	mux.Handle("GET /api/models", s.Authenticate(http.HandlerFunc(s.listModels)))
	mux.Handle("POST /api/providers/{id}/models", s.Authenticate(http.HandlerFunc(s.createModel)))
	mux.Handle("PUT /api/models/{id}", s.Authenticate(http.HandlerFunc(s.updateModel)))
	mux.Handle("DELETE /api/models/{id}", s.Authenticate(http.HandlerFunc(s.deleteModel)))
	mux.Handle("POST /api/models/{id}/restore", s.Authenticate(http.HandlerFunc(s.restoreModel)))
	s.registerOpenAI(mux)
}

func (s *Server) Authenticate(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !s.authorized(r) {
			w.Header().Set("WWW-Authenticate", "Bearer")
			writeError(w, http.StatusUnauthorized, "访问密钥无效")
			return
		}
		next.ServeHTTP(w, r)
	})
}

func (s *Server) authorized(r *http.Request) bool {
	const prefix = "Bearer "
	auth := r.Header.Get("Authorization")
	return strings.HasPrefix(auth, prefix) &&
		subtle.ConstantTimeCompare([]byte(strings.TrimPrefix(auth, prefix)), []byte(s.masterKey)) == 1
}

func (s *Server) listProviders(w http.ResponseWriter, r *http.Request) {
	providers, err := s.store.ListProviders(r.Context(), false)
	if err != nil {
		writeError(w, http.StatusInternalServerError, "读取渠道失败")
		return
	}
	views := make([]providerView, 0, len(providers))
	for _, p := range providers {
		v := toView(p)
		records, _ := s.store.ListModels(r.Context())
		for _, m := range records {
			if m.ChannelID == p.ID {
				v.ModelRecords = append(v.ModelRecords, m)
			}
		}
		views = append(views, v)
	}
	writeJSON(w, http.StatusOK, views)
}

type modelInput struct {
	ModelID string  `json:"model_id"`
	Alias   *string `json:"model_alias"`
	Source  string  `json:"source"`
	Enabled *bool   `json:"enabled"`
}

func (s *Server) listModels(w http.ResponseWriter, r *http.Request) {
	ms, e := s.store.ListModels(r.Context())
	if e != nil {
		writeError(w, 500, e.Error())
		return
	}
	writeJSON(w, 200, map[string]any{"models": ms})
}
func (s *Server) createModel(w http.ResponseWriter, r *http.Request) {
	id, ok := pathID(w, r)
	if !ok {
		return
	}
	var in modelInput
	if e := decodeJSON(r, &in); e != nil {
		writeError(w, 400, e.Error())
		return
	}
	en := true
	if in.Enabled != nil {
		en = *in.Enabled
	}
	m, e := s.store.CreateModel(r.Context(), id, in.ModelID, in.Alias, in.Source, en)
	if e != nil {
		writeModelStoreError(w, e)
		return
	}
	writeJSON(w, 201, m)
}
func (s *Server) updateModel(w http.ResponseWriter, r *http.Request) {
	id, ok := pathID(w, r)
	if !ok {
		return
	}
	var in modelInput
	if e := decodeJSON(r, &in); e != nil {
		writeError(w, 400, e.Error())
		return
	}
	en := true
	if in.Enabled != nil {
		en = *in.Enabled
	}
	if e := s.store.UpdateModel(r.Context(), id, in.Alias, en); e != nil {
		writeModelStoreError(w, e)
		return
	}
	writeJSON(w, 200, map[string]bool{"ok": true})
}
func (s *Server) deleteModel(w http.ResponseWriter, r *http.Request) {
	id, ok := pathID(w, r)
	if !ok {
		return
	}
	if e := s.store.DeleteModel(r.Context(), id); e != nil {
		writeError(w, 404, e.Error())
		return
	}
	writeJSON(w, 200, map[string]bool{"ok": true})
}
func (s *Server) restoreModel(w http.ResponseWriter, r *http.Request) {
	id, ok := pathID(w, r)
	if !ok {
		return
	}
	if e := s.store.RestoreModel(r.Context(), id); e != nil {
		writeModelStoreError(w, e)
		return
	}
	writeJSON(w, 200, map[string]bool{"ok": true})
}

func writeModelStoreError(w http.ResponseWriter, err error) {
	switch {
	case errors.Is(err, store.ErrNotFound):
		writeError(w, http.StatusNotFound, "模型或渠道不存在")
	case errors.Is(err, store.ErrConflict):
		writeError(w, http.StatusConflict, "模型配置冲突")
	default:
		writeError(w, http.StatusBadRequest, "模型请求无效")
	}
}

func (s *Server) createProvider(w http.ResponseWriter, r *http.Request) {
	var in domain.ProviderInput
	if err := decodeJSON(r, &in); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	if err := store.ValidateInput(in); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	p, err := providerFromInput(in, "")
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	if in.Models == nil || len(p.Models) == 0 {
		writeError(w, http.StatusBadRequest, "at least one model is required")
		return
	}
	created, err := s.store.CreateProvider(r.Context(), p)
	if err != nil {
		writeProviderStoreError(w, err, "创建渠道失败")
		return
	}
	writeJSON(w, http.StatusCreated, toView(created))
}

func (s *Server) updateProvider(w http.ResponseWriter, r *http.Request) {
	id, ok := pathID(w, r)
	if !ok {
		return
	}
	existing, err := s.store.GetProvider(r.Context(), id)
	if errors.Is(err, store.ErrNotFound) {
		writeError(w, http.StatusNotFound, "渠道不存在")
		return
	}
	if err != nil {
		writeError(w, http.StatusInternalServerError, "读取渠道失败")
		return
	}
	var in domain.ProviderInput
	if err := decodeJSON(r, &in); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	if err := store.ValidateInput(in); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	p, err := providerFromInput(in, existing.APIKey)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	p.QuotaLimit, p.QuotaUsed = existing.QuotaLimit, existing.QuotaUsed
	updated, err := s.store.UpdateProvider(r.Context(), id, p)
	if err != nil {
		writeProviderStoreError(w, err, "更新渠道失败")
		return
	}
	writeJSON(w, http.StatusOK, toView(updated))
}

func writeProviderStoreError(w http.ResponseWriter, err error, fallback string) {
	switch {
	case errors.Is(err, store.ErrConflict):
		writeError(w, http.StatusConflict, "渠道名称已存在")
	case errors.Is(err, store.ErrNotFound):
		writeError(w, http.StatusNotFound, "渠道不存在")
	default:
		writeError(w, http.StatusInternalServerError, fallback)
	}
}

func (s *Server) deleteProvider(w http.ResponseWriter, r *http.Request) {
	id, ok := pathID(w, r)
	if !ok {
		return
	}
	if err := s.store.DeleteProvider(r.Context(), id); errors.Is(err, store.ErrNotFound) {
		writeError(w, http.StatusNotFound, "渠道不存在")
		return
	} else if err != nil {
		writeError(w, http.StatusInternalServerError, "删除渠道失败")
		return
	}
	writeJSON(w, http.StatusOK, map[string]bool{"ok": true})
}

func (s *Server) refreshModels(w http.ResponseWriter, r *http.Request) {
	id, ok := pathID(w, r)
	if !ok {
		return
	}
	p, err := s.store.GetProvider(r.Context(), id)
	if errors.Is(err, store.ErrNotFound) {
		writeError(w, http.StatusNotFound, "渠道不存在")
		return
	}
	if err != nil {
		writeError(w, http.StatusInternalServerError, "读取渠道失败")
		return
	}
	input := modelPreviewInput{
		BaseURL: p.BaseURL, APIKey: p.APIKey, ProviderType: p.ProviderType,
	}
	if r.ContentLength != 0 {
		if err := decodeJSON(r, &input); err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		if strings.TrimSpace(input.APIKey) == "" {
			input.APIKey = p.APIKey
		}
	}
	models, err := s.generator.FetchModels(r.Context(), input.BaseURL, input.APIKey, input.ProviderType)
	if err != nil {
		writeError(w, http.StatusBadGateway, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"models":  models,
		"message": fmt.Sprintf("已加载 %d 个可用模型，请搜索并选择", len(models)),
	})
}

func (s *Server) previewModels(w http.ResponseWriter, r *http.Request) {
	var in modelPreviewInput
	if err := decodeJSON(r, &in); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	models, err := s.generator.FetchModels(r.Context(), in.BaseURL, in.APIKey, in.ProviderType)
	if err != nil {
		writeError(w, http.StatusBadGateway, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"models":  models,
		"message": fmt.Sprintf("已加载 %d 个可用模型，请搜索并选择", len(models)),
	})
}

func (s *Server) testModel(w http.ResponseWriter, r *http.Request) {
	var in modelTestInput
	if err := decodeJSON(r, &in); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	if err := store.ValidateInput(domain.ProviderInput{Name: "模型测试", ProviderType: in.ProviderType}); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	baseURL, err := generate.NormalizeBaseURL(in.BaseURL, in.ProviderType)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	apiKey := strings.TrimSpace(in.APIKey)
	if apiKey == "" && in.ProviderID != nil && s.store != nil {
		provider, getErr := s.store.GetProvider(r.Context(), *in.ProviderID)
		if getErr == nil {
			apiKey = provider.APIKey
		}
	}
	result, err := s.generator.TestGenerate(r.Context(), domain.Provider{
		Name:         in.ProviderType,
		ProviderType: in.ProviderType,
		BaseURL:      baseURL,
		APIKey:       apiKey,
	}, in.Prompt, in.Model, in.Size)
	if err != nil {
		writeError(w, http.StatusBadGateway, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, result)
}

func providerFromInput(in domain.ProviderInput, existingKey string) (domain.Provider, error) {
	baseURL, err := generate.NormalizeBaseURL(in.BaseURL, in.ProviderType)
	if err != nil {
		return domain.Provider{}, err
	}
	apiKey := strings.TrimSpace(in.APIKey)
	if apiKey == "" {
		apiKey = existingKey
	}
	active := true
	if in.IsActive != nil {
		active = *in.IsActive
	}
	var models []string
	if in.Models != nil {
		models = cleanModels(*in.Models)
	}
	seenModels := map[string]bool{}
	if in.Models != nil {
		for _, raw := range *in.Models {
			model := strings.TrimSpace(raw)
			if model != "" && seenModels[model] {
				return domain.Provider{}, errors.New("同一渠道下 model_id 不能重复")
			}
			seenModels[model] = true
		}
	}
	if false && len(models) == 0 {
		return domain.Provider{}, errors.New("请至少选择或手动添加一个模型")
	}
	return domain.Provider{
		Name: strings.TrimSpace(in.Name), ProviderType: in.ProviderType, BaseURL: baseURL,
		APIKey: apiKey, QuotaLimit: 100, IsActive: active, Models: models, ModelsProvided: in.Models != nil,
	}, nil
}

func cleanModels(models []string) []string {
	clean := make([]string, 0, len(models))
	seen := make(map[string]bool)
	for _, model := range models {
		model = strings.TrimSpace(model)
		if model != "" && !seen[model] {
			clean = append(clean, model)
			seen[model] = true
		}
	}
	return clean
}

func toView(p domain.Provider) providerView {
	return providerView{ID: p.ID, Name: p.Name, ProviderType: p.ProviderType, BaseURL: p.BaseURL,
		APIKeyConfigured: p.APIKey != "", QuotaUsed: p.QuotaUsed, IsActive: p.IsActive, Models: p.Models}
}

func pathID(w http.ResponseWriter, r *http.Request) (int64, bool) {
	id, err := strconv.ParseInt(r.PathValue("id"), 10, 64)
	if err != nil || id < 1 {
		writeError(w, http.StatusBadRequest, "渠道 ID 无效")
		return 0, false
	}
	return id, true
}

func decodeJSON(r *http.Request, dst any) error {
	defer r.Body.Close()
	decoder := json.NewDecoder(io.LimitReader(r.Body, 1<<20))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(dst); err != nil {
		return errors.New("请求数据格式无效")
	}
	return nil
}

func writeError(w http.ResponseWriter, status int, message string) {
	writeJSON(w, status, map[string]string{"error": message})
}

func writeJSON(w http.ResponseWriter, status int, value any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(value)
}
