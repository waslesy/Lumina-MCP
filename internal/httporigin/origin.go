package httporigin

import (
	"context"
	"net/http"
	"strings"
)

type contextKey struct{}

func FromRequest(r *http.Request) string {
	scheme := firstForwardedValue(r.Header.Get("X-Forwarded-Proto"))
	if scheme == "" {
		if r.TLS != nil {
			scheme = "https"
		} else {
			scheme = "http"
		}
	}
	host := firstForwardedValue(r.Header.Get("X-Forwarded-Host"))
	if host == "" {
		host = r.Host
	}
	if host == "" {
		return ""
	}
	return scheme + "://" + host
}

func WithContext(ctx context.Context, origin string) context.Context {
	return context.WithValue(ctx, contextKey{}, strings.TrimRight(origin, "/"))
}

func FromContext(ctx context.Context) string {
	origin, _ := ctx.Value(contextKey{}).(string)
	return origin
}

func Resolve(origin, value string) string {
	if value == "" || strings.HasPrefix(value, "https://") || strings.HasPrefix(value, "http://") {
		return value
	}
	if strings.HasPrefix(value, "/") && origin != "" {
		return strings.TrimRight(origin, "/") + value
	}
	return value
}

func firstForwardedValue(value string) string {
	if index := strings.IndexByte(value, ','); index >= 0 {
		value = value[:index]
	}
	return strings.TrimSpace(value)
}
