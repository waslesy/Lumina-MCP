package main

import (
	"context"
	"flag"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"
)

func TestStdioHelper(t *testing.T) {
	if os.Getenv("LUMINA_TEST_STDIO") != "1" {
		return
	}
	os.Args = []string{os.Args[0], "--stdio"}
	flag.CommandLine = flag.NewFlagSet(os.Args[0], flag.ExitOnError)
	main()
	os.Exit(0)
}

func TestStdioTransport(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	dir := t.TempDir()
	cmd := exec.CommandContext(ctx, os.Args[0], "-test.run=^TestStdioHelper$")
	cmd.Env = append(os.Environ(),
		"LUMINA_TEST_STDIO=1",
		"LUMINA_ENV_FILE="+filepath.Join(dir, ".env"),
		"LUMINA_DB="+filepath.Join(dir, "lumina.db"),
		"LUMINA_ADDR=127.0.0.1:0",
	)
	client := mcp.NewClient(&mcp.Implementation{Name: "stdio-test", Version: "1"}, nil)
	session, err := client.Connect(ctx, &mcp.CommandTransport{Command: cmd}, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer session.Close()

	tools, err := session.ListTools(ctx, nil)
	if err != nil {
		t.Fatal(err)
	}
	names := make([]string, 0, len(tools.Tools))
	for _, tool := range tools.Tools {
		names = append(names, tool.Name)
	}
	slices.Sort(names)
	want := []string{"generate_image", "list_available_models", "pollinations_pip_get_generate_image"}
	if !slices.Equal(names, want) {
		t.Fatalf("tools = %v, want %v", names, want)
	}

	result, err := session.CallTool(ctx, &mcp.CallToolParams{
		Name:      "list_available_models",
		Arguments: map[string]any{},
	})
	if err != nil {
		t.Fatal(err)
	}
	if result.IsError || len(result.Content) == 0 {
		t.Fatalf("unexpected result: %+v", result)
	}
	if err := session.Close(); err != nil {
		t.Fatal(err)
	}
}
