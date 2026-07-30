package httporigin

import (
	"net/http/httptest"
	"testing"
)

func TestFromRequestHonorsForwardedOrigin(t *testing.T) {
	request := httptest.NewRequest("GET", "http://127.0.0.1/mcp", nil)
	request.Header.Set("X-Forwarded-Proto", "https")
	request.Header.Set("X-Forwarded-Host", "images.example.com")

	if got := FromRequest(request); got != "https://images.example.com" {
		t.Fatalf("origin = %q", got)
	}
}

func TestResolveTemporaryMediaURL(t *testing.T) {
	got := Resolve("https://images.example.com", "/media/token.png")
	if got != "https://images.example.com/media/token.png" {
		t.Fatalf("resolved URL = %q", got)
	}
}
