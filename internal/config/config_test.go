package config

import (
	"os"
	"path/filepath"
	"testing"
)

func TestLoadFromEnvFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), ".env")
	content := "LUMINA_ADDR=localhost:3000\nLUMINA_DB='data/lumina.db'\nLUMINA_MCP_KEY=\"file-secret\"\n"
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("LUMINA_ENV_FILE", path)
	t.Setenv("LUMINA_ADDR", "")
	t.Setenv("LUMINA_DB", "")
	t.Setenv("LUMINA_MCP_KEY", "")

	got, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	if !got.EnvLoaded || got.Addr != "localhost:3000" || got.DBPath != "data/lumina.db" || got.MasterKey != "file-secret" {
		t.Fatalf("unexpected config: %+v", got)
	}
}

func TestProcessEnvironmentTakesPrecedence(t *testing.T) {
	path := filepath.Join(t.TempDir(), ".env")
	if err := os.WriteFile(path, []byte("LUMINA_MCP_KEY=file-secret\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("LUMINA_ENV_FILE", path)
	t.Setenv("LUMINA_MCP_KEY", "process-secret")

	got, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	if got.MasterKey != "process-secret" {
		t.Fatalf("MasterKey = %q, want process-secret", got.MasterKey)
	}
}

func TestLoadDefaultsWhenFileDoesNotExist(t *testing.T) {
	t.Setenv("LUMINA_ENV_FILE", filepath.Join(t.TempDir(), "missing.env"))
	t.Setenv("LUMINA_ADDR", "")
	t.Setenv("LUMINA_DB", "")
	t.Setenv("LUMINA_MCP_KEY", "")

	got, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	if got.EnvLoaded || got.Addr != defaultAddr || got.DBPath != defaultDBPath || got.MasterKey != defaultMasterKey {
		t.Fatalf("unexpected defaults: %+v", got)
	}
}
