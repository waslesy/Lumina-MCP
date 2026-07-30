package httpapi

import (
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/waslesy/lumina-mcp/internal/domain"
	"github.com/waslesy/lumina-mcp/internal/httporigin"
)

type openAIModel struct {
	ID      string `json:"id"`
	Object  string `json:"object"`
	Created int64  `json:"created"`
	OwnedBy string `json:"owned_by"`
}

type openAIImageRequest struct {
	Prompt         string `json:"prompt"`
	Model          string `json:"model"`
	N              int    `json:"n"`
	Quality        string `json:"quality"`
	ResponseFormat string `json:"response_format"`
	Size           string `json:"size"`
	Style          string `json:"style"`
	User           string `json:"user"`
}

type openAIImageData struct {
	URL     string `json:"url,omitempty"`
	B64JSON string `json:"b64_json,omitempty"`
}

const maxRemoteImageBytes int64 = 32 << 20

func (s *Server) registerOpenAI(mux *http.ServeMux) {
	mux.Handle("GET /v1/models", s.authenticateOpenAI(http.HandlerFunc(s.listOpenAIModels)))
	mux.Handle("GET /v1/models/{model...}", s.authenticateOpenAI(http.HandlerFunc(s.retrieveOpenAIModel)))
	mux.Handle("POST /v1/images/generations", s.authenticateOpenAI(http.HandlerFunc(s.generateOpenAIImage)))
}

func (s *Server) authenticateOpenAI(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !s.authorized(r) {
			w.Header().Set("WWW-Authenticate", "Bearer")
			writeOpenAIError(w, http.StatusUnauthorized, "Incorrect API key provided", "authentication_error", "", "invalid_api_key")
			return
		}
		next.ServeHTTP(w, r)
	})
}

func (s *Server) listOpenAIModels(w http.ResponseWriter, r *http.Request) {
	models, err := s.availableOpenAIModels(r)
	if err != nil {
		writeOpenAIError(w, http.StatusInternalServerError, "Failed to list models", "api_error", "", "")
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"object": "list", "data": models})
}

func (s *Server) retrieveOpenAIModel(w http.ResponseWriter, r *http.Request) {
	requested := r.PathValue("model")
	models, err := s.availableOpenAIModels(r)
	if err != nil {
		writeOpenAIError(w, http.StatusInternalServerError, "Failed to retrieve model", "api_error", "", "")
		return
	}
	for _, model := range models {
		if model.ID == requested {
			writeJSON(w, http.StatusOK, model)
			return
		}
	}
	writeOpenAIError(w, http.StatusNotFound, "The model '"+requested+"' does not exist or is not enabled", "invalid_request_error", "model", "model_not_found")
}

func (s *Server) availableOpenAIModels(r *http.Request) ([]openAIModel, error) {
	available, err := s.store.ListAvailableModels(r.Context())
	if err != nil {
		return nil, err
	}
	models := make([]openAIModel, 0)
	seen := make(map[string]bool)
	for _, model := range available {
		modelID := model.EffectiveID
		if modelID == "" || seen[modelID] {
			continue
		}
		seen[modelID] = true
		models = append(models, openAIModel{
			ID: modelID, Object: "model", Created: 0, OwnedBy: model.ChannelName,
		})
	}
	return models, nil
}

func (s *Server) generateOpenAIImage(w http.ResponseWriter, r *http.Request) {
	// Image generation can legitimately exceed the server's short management
	// write deadline. Clear only this response's deadline; request cancellation
	// still propagates through r.Context() to the generator.
	clearGenerationWriteDeadline(w)
	var input openAIImageRequest
	if err := decodeOpenAIJSON(r, &input); err != nil {
		writeOpenAIError(w, http.StatusBadRequest, err.Error(), "invalid_request_error", "", "invalid_json")
		return
	}
	input.Prompt = strings.TrimSpace(input.Prompt)
	if input.Prompt == "" {
		writeOpenAIError(w, http.StatusBadRequest, "prompt is required", "invalid_request_error", "prompt", "")
		return
	}
	if input.N == 0 {
		input.N = 1
	}
	if input.N < 1 || input.N > 10 {
		writeOpenAIError(w, http.StatusBadRequest, "n must be between 1 and 10", "invalid_request_error", "n", "")
		return
	}
	if input.ResponseFormat == "" {
		input.ResponseFormat = "url"
	}
	if input.ResponseFormat != "url" && input.ResponseFormat != "b64_json" {
		writeOpenAIError(w, http.StatusBadRequest, "response_format must be url or b64_json", "invalid_request_error", "response_format", "")
		return
	}

	images := make([]openAIImageData, 0, input.N)
	for range input.N {
		result, err := s.generator.Generate(r.Context(), domain.GenerateInput{
			Prompt: input.Prompt, Model: input.Model, Size: input.Size, ResponseFormat: input.ResponseFormat,
		})
		if err != nil {
			writeOpenAIError(w, openAIStatus(err), err.Error(), "api_error", "", "")
			return
		}
		var image openAIImageData
		if input.ResponseFormat == "b64_json" {
			if data, _, ok := s.generator.ReadMedia(result.URL); ok {
				image = openAIImageData{B64JSON: base64.StdEncoding.EncodeToString(data)}
			} else {
				image, err = remoteImageAsBase64(r, result.URL)
			}
		} else {
			result.URL = httporigin.Resolve(httporigin.FromRequest(r), result.URL)
			image, err = formatOpenAIImage(result.URL, input.ResponseFormat)
		}
		if err != nil {
			writeOpenAIError(w, http.StatusBadGateway, err.Error(), "api_error", "response_format", "")
			return
		}
		images = append(images, image)
	}
	writeJSON(w, http.StatusOK, map[string]any{"created": time.Now().Unix(), "data": images})
}

func clearGenerationWriteDeadline(w http.ResponseWriter) {
	_ = http.NewResponseController(w).SetWriteDeadline(time.Time{})
}

func remoteImageAsBase64(r *http.Request, rawURL string) (openAIImageData, error) {
	u, err := url.Parse(rawURL)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return openAIImageData{}, errors.New("upstream returned an invalid image URL")
	}
	req, err := http.NewRequestWithContext(r.Context(), http.MethodGet, u.String(), nil)
	if err != nil {
		return openAIImageData{}, fmt.Errorf("download image: %w", err)
	}
	resp, err := (&http.Client{Timeout: 30 * time.Second}).Do(req)
	if err != nil {
		return openAIImageData{}, fmt.Errorf("download image: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return openAIImageData{}, fmt.Errorf("download image: upstream returned HTTP %d", resp.StatusCode)
	}
	contentType := strings.TrimSpace(strings.Split(resp.Header.Get("Content-Type"), ";")[0])
	if !strings.HasPrefix(contentType, "image/") {
		return openAIImageData{}, errors.New("downloaded response is not an image")
	}
	data, err := io.ReadAll(io.LimitReader(resp.Body, maxRemoteImageBytes+1))
	if err != nil {
		return openAIImageData{}, fmt.Errorf("read downloaded image: %w", err)
	}
	if int64(len(data)) > maxRemoteImageBytes {
		return openAIImageData{}, errors.New("downloaded image exceeds the 32 MiB limit")
	}
	return openAIImageData{B64JSON: base64.StdEncoding.EncodeToString(data)}, nil
}

func formatOpenAIImage(result, responseFormat string) (openAIImageData, error) {
	if responseFormat == "url" {
		return openAIImageData{URL: result}, nil
	}
	const marker = ";base64,"
	index := strings.Index(result, marker)
	if !strings.HasPrefix(result, "data:") || index < 0 {
		return openAIImageData{}, errors.New("upstream did not return b64_json data")
	}
	return openAIImageData{B64JSON: result[index+len(marker):]}, nil
}

func decodeOpenAIJSON(r *http.Request, destination any) error {
	defer r.Body.Close()
	decoder := json.NewDecoder(io.LimitReader(r.Body, 2<<20))
	if err := decoder.Decode(destination); err != nil {
		return errors.New("invalid JSON body")
	}
	return nil
}

func openAIStatus(err error) int {
	message := err.Error()
	if strings.Contains(message, "不能为空") || strings.Contains(message, "没有已启用") ||
		strings.Contains(message, "不支持") || strings.Contains(message, "模型") {
		return http.StatusBadRequest
	}
	return http.StatusBadGateway
}

func writeOpenAIError(w http.ResponseWriter, status int, message, errorType, parameter, code string) {
	var param any
	if parameter != "" {
		param = parameter
	}
	var errorCode any
	if code != "" {
		errorCode = code
	}
	writeJSON(w, status, map[string]any{
		"error": map[string]any{
			"message": message,
			"type":    errorType,
			"param":   param,
			"code":    errorCode,
		},
	})
}
