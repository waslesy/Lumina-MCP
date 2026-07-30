package generate

import (
	"crypto/rand"
	"encoding/hex"
	"errors"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	defaultMediaTTL      = time.Hour
	defaultMediaMaxBytes = 128 << 20
)

type mediaItem struct {
	data        []byte
	contentType string
	createdAt   time.Time
	expiresAt   time.Time
}

type temporaryMediaStore struct {
	mu       sync.Mutex
	items    map[string]mediaItem
	total    int64
	ttl      time.Duration
	maxBytes int64
}

func newTemporaryMediaStore(ttl time.Duration, maxBytes int64) *temporaryMediaStore {
	return &temporaryMediaStore{
		items:    make(map[string]mediaItem),
		ttl:      ttl,
		maxBytes: maxBytes,
	}
}

func (s *temporaryMediaStore) save(data []byte, contentType string) (string, error) {
	if len(data) == 0 {
		return "", errors.New("image data is empty")
	}
	contentType = strings.ToLower(strings.TrimSpace(strings.Split(contentType, ";")[0]))
	extension := imageExtension(contentType)
	if extension == "" {
		detected := strings.ToLower(strings.Split(http.DetectContentType(data), ";")[0])
		contentType = detected
		extension = imageExtension(detected)
	}
	if extension == "" {
		return "", errors.New("unsupported image content type")
	}
	if int64(len(data)) > s.maxBytes {
		return "", errors.New("image exceeds temporary media cache capacity")
	}

	tokenBytes := make([]byte, 18)
	if _, err := rand.Read(tokenBytes); err != nil {
		return "", err
	}
	name := hex.EncodeToString(tokenBytes) + extension
	now := time.Now()
	item := mediaItem{
		data:        data,
		contentType: contentType,
		createdAt:   now,
		expiresAt:   now.Add(s.ttl),
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	s.removeExpiredLocked(now)
	for s.total+int64(len(data)) > s.maxBytes {
		if !s.removeOldestLocked() {
			break
		}
	}
	s.items[name] = item
	s.total += int64(len(data))
	return "/media/" + name, nil
}

func (s *temporaryMediaStore) read(mediaPath string) ([]byte, string, bool) {
	name := strings.TrimPrefix(mediaPath, "/media/")
	if name == mediaPath || name == "" || strings.ContainsAny(name, `/\`) {
		return nil, "", false
	}
	now := time.Now()
	s.mu.Lock()
	defer s.mu.Unlock()
	item, ok := s.items[name]
	if !ok {
		return nil, "", false
	}
	if !item.expiresAt.After(now) {
		delete(s.items, name)
		s.total -= int64(len(item.data))
		return nil, "", false
	}
	return item.data, item.contentType, true
}

func (s *temporaryMediaStore) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		w.Header().Set("Allow", "GET, HEAD")
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	data, contentType, ok := s.read(r.URL.Path)
	if !ok {
		http.NotFound(w, r)
		return
	}
	w.Header().Set("Content-Type", contentType)
	w.Header().Set("Content-Length", strconv.Itoa(len(data)))
	w.Header().Set("Cache-Control", "private, max-age="+strconv.FormatInt(int64(s.ttl/time.Second), 10))
	w.Header().Set("Content-Disposition", "inline")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	if r.Method == http.MethodGet {
		_, _ = w.Write(data)
	}
}

func (s *temporaryMediaStore) removeExpiredLocked(now time.Time) {
	for name, item := range s.items {
		if !item.expiresAt.After(now) {
			delete(s.items, name)
			s.total -= int64(len(item.data))
		}
	}
}

func (s *temporaryMediaStore) removeOldestLocked() bool {
	var oldestName string
	var oldestTime time.Time
	for name, item := range s.items {
		if oldestName == "" || item.createdAt.Before(oldestTime) {
			oldestName = name
			oldestTime = item.createdAt
		}
	}
	if oldestName == "" {
		return false
	}
	s.total -= int64(len(s.items[oldestName].data))
	delete(s.items, oldestName)
	return true
}

func imageExtension(contentType string) string {
	switch contentType {
	case "image/png":
		return ".png"
	case "image/jpeg":
		return ".jpg"
	case "image/webp":
		return ".webp"
	case "image/gif":
		return ".gif"
	case "image/avif":
		return ".avif"
	default:
		return ""
	}
}
