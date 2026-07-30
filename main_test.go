package main

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func TestRootServesManagementPage(t *testing.T) {
	mux := http.NewServeMux()
	registerPages(mux)

	response := httptest.NewRecorder()
	mux.ServeHTTP(response, httptest.NewRequest(http.MethodGet, "/", nil))

	if response.Code != http.StatusOK {
		t.Fatalf("status = %d, want %d", response.Code, http.StatusOK)
	}
	if !strings.Contains(response.Body.String(), "渠道管理") {
		t.Fatal("root response does not contain the management page")
	}
}

func TestMCPStreamingHandlerClearsShortWriteDeadlineAndHonorsCancel(t *testing.T) {
	done := make(chan struct{})
	started := make(chan struct{}, 2)
	h := mcpStreamingHandler(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		started <- struct{}{}
		select {
		case <-time.After(40 * time.Millisecond):
			_, _ = w.Write([]byte("ok"))
		case <-r.Context().Done():
			close(done)
		}
	}))
	server := httptest.NewUnstartedServer(h)
	server.Config.WriteTimeout = 5 * time.Millisecond
	server.Start()
	defer server.Close()
	resp, err := server.Client().Get(server.URL)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	ctx, cancel := context.WithCancel(context.Background())
	req, _ := http.NewRequestWithContext(ctx, http.MethodGet, server.URL, nil)
	go func() { _, _ = server.Client().Do(req) }()
	<-started
	<-started
	cancel()
	select {
	case <-done:
	case <-time.After(time.Second):
		t.Fatal("stream handler did not observe cancellation")
	}
}

func TestProvidersRedirectsToRoot(t *testing.T) {
	mux := http.NewServeMux()
	registerPages(mux)

	response := httptest.NewRecorder()
	mux.ServeHTTP(response, httptest.NewRequest(http.MethodGet, "/providers", nil))

	if response.Code != http.StatusTemporaryRedirect {
		t.Fatalf("status = %d, want %d", response.Code, http.StatusTemporaryRedirect)
	}
	if location := response.Header().Get("Location"); location != "/" {
		t.Fatalf("Location = %q, want /", location)
	}
}
