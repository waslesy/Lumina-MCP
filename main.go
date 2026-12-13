package main

import (
	"context"
	"embed"
	"flag"
	"io/fs"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"syscall"
	"time"

	"github.com/waslesy/lumina-mcp/internal/config"
	"github.com/waslesy/lumina-mcp/internal/generate"
	"github.com/waslesy/lumina-mcp/internal/httpapi"
	"github.com/waslesy/lumina-mcp/internal/mcpserver"
	"github.com/waslesy/lumina-mcp/internal/store"
)

//go:embed static/* static/js/* static/css/*
var staticFiles embed.FS

func main() {
	stdio := flag.Bool("stdio", false, "serve MCP over standard input and output")
	flag.Parse()

	cfg, err := config.Load()
	if err != nil {
		log.Fatalf("load configuration: %v", err)
	}
	if cfg.EnvLoaded {
		log.Printf("Configuration loaded from %s", cfg.EnvFile)
	}

	dbPath := cfg.DBPath
	if !filepath.IsAbs(dbPath) {
		dbPath = filepath.Clean(dbPath)
	}

	db, err := store.Open(dbPath)
	if err != nil {
		log.Fatalf("open database: %v", err)
	}
	defer db.Close()
	generator := generate.New(db)
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	if *stdio {
		if err := runStdio(ctx, generator); err != nil && ctx.Err() == nil {
			log.Fatalf("stdio server stopped: %v", err)
		}
		return
	}
	api := httpapi.New(db, generator, cfg.MasterKey)

	mux := http.NewServeMux()
	api.Register(mux)
	registerPages(mux)
	staticRoot, _ := fs.Sub(staticFiles, "static")
	mux.Handle("/static/", http.StripPrefix("/static/", http.FileServer(http.FS(staticRoot))))
	mux.Handle("/media/", generator.MediaHandler())
	baseMCPHandler := api.Authenticate(mcpserver.New(generator))
	// Streamable HTTP sessions can live for the MCP session timeout (30m), so
	// clear only the connection's write deadline for MCP requests. The main
	// server keeps its short WriteTimeout for ordinary HTTP endpoints.
	mcpHandler := mcpStreamingHandler(baseMCPHandler)
	mux.Handle("/mcp", mcpHandler)
	mux.Handle("/mcp/", mcpHandler)

	server := &http.Server{
		Addr:              cfg.Addr,
		Handler:           securityHeaders(mux),
		ReadHeaderTimeout: 10 * time.Second,
		ReadTimeout:       30 * time.Second,
		WriteTimeout:      130 * time.Second,
		IdleTimeout:       2 * time.Minute,
	}
	go func() {
		<-ctx.Done()
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = server.Shutdown(shutdownCtx)
	}()

	log.Printf("Lumina MCP 2.0 listening on http://%s", cfg.Addr)
	log.Printf("Management: http://%s", cfg.Addr)
	log.Printf("OpenAI API: http://%s/v1", cfg.Addr)
	log.Printf("MCP endpoint: http://%s/mcp", cfg.Addr)
	if err := server.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		log.Fatalf("server stopped: %v", err)
	}
}

func runStdio(ctx context.Context, generator *generate.Service) error {
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return err
	}
	defer listener.Close()
	mux := http.NewServeMux()
	mux.Handle("/media/", generator.MediaHandler())
	server := &http.Server{
		Handler:           securityHeaders(mux),
		ReadHeaderTimeout: 10 * time.Second,
		WriteTimeout:      130 * time.Second,
		IdleTimeout:       2 * time.Minute,
	}
	defer server.Close()
	go func() {
		if err := server.Serve(listener); err != nil && err != http.ErrServerClosed {
			log.Printf("stdio media server stopped: %v", err)
		}
	}()
	origin := "http://" + listener.Addr().String()
	return mcpserver.RunStdio(ctx, generator, origin)
}

func mcpStreamingHandler(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = http.NewResponseController(w).SetWriteDeadline(time.Time{})
		next.ServeHTTP(w, r)
	})
}

func registerPages(mux *http.ServeMux) {
	page := func(name string) http.HandlerFunc {
		return func(w http.ResponseWriter, r *http.Request) {
			if r.Method != http.MethodGet {
				w.WriteHeader(http.StatusMethodNotAllowed)
				return
			}
			http.ServeFileFS(w, r, staticFiles, "static/"+name)
		}
	}
	mux.HandleFunc("GET /{$}", page("providers.html"))
	mux.HandleFunc("GET /login", page("login.html"))
	mux.HandleFunc("GET /providers", func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, "/", http.StatusTemporaryRedirect)
	})
}

func securityHeaders(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("X-Content-Type-Options", "nosniff")
		w.Header().Set("X-Frame-Options", "DENY")
		w.Header().Set("Referrer-Policy", "no-referrer")
		next.ServeHTTP(w, r)
	})
}
