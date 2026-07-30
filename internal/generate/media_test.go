package generate

import (
	"bytes"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

func TestTemporaryMediaHandlerServesCachedImage(t *testing.T) {
	store := newTemporaryMediaStore(time.Hour, 1<<20)
	mediaPath, err := store.save([]byte("image"), "image/png")
	if err != nil {
		t.Fatal(err)
	}

	request := httptest.NewRequest(http.MethodGet, mediaPath, nil)
	response := httptest.NewRecorder()
	store.ServeHTTP(response, request)

	if response.Code != http.StatusOK {
		t.Fatalf("status = %d", response.Code)
	}
	if response.Header().Get("Content-Type") != "image/png" {
		t.Fatalf("content type = %q", response.Header().Get("Content-Type"))
	}
	if !bytes.Equal(response.Body.Bytes(), []byte("image")) {
		t.Fatalf("body = %q", response.Body.Bytes())
	}
}

func TestTemporaryMediaStoreEvictsOldestImage(t *testing.T) {
	store := newTemporaryMediaStore(time.Hour, 10)
	first, err := store.save([]byte("123456"), "image/png")
	if err != nil {
		t.Fatal(err)
	}
	second, err := store.save([]byte("abcdef"), "image/png")
	if err != nil {
		t.Fatal(err)
	}

	if _, _, ok := store.read(first); ok {
		t.Fatal("oldest image should have been evicted")
	}
	if data, _, ok := store.read(second); !ok || !bytes.Equal(data, []byte("abcdef")) {
		t.Fatal("newest image should remain cached")
	}
}
