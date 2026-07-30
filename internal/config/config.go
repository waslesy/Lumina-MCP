package config

import (
	"bufio"
	"errors"
	"fmt"
	"os"
	"strconv"
	"strings"
)

const (
	defaultEnvFile   = ".env"
	defaultAddr      = "127.0.0.1:26212"
	defaultDBPath    = "lumina.db"
	defaultMasterKey = "lumina-mcp-key"
)

// Config contains the process-level settings loaded at startup.
type Config struct {
	Addr      string
	DBPath    string
	MasterKey string
	EnvFile   string
	EnvLoaded bool
}

// Load reads configuration from .env. Existing process environment variables
// take precedence over values from the file.
func Load() (Config, error) {
	envFile := strings.TrimSpace(os.Getenv("LUMINA_ENV_FILE"))
	if envFile == "" {
		envFile = defaultEnvFile
	}

	fileValues, loaded, err := readEnvFile(envFile)
	if err != nil {
		return Config{}, fmt.Errorf("load %s: %w", envFile, err)
	}
	value := func(name, fallback string) string {
		if current := strings.TrimSpace(os.Getenv(name)); current != "" {
			return current
		}
		if fromFile := strings.TrimSpace(fileValues[name]); fromFile != "" {
			return fromFile
		}
		return fallback
	}

	return Config{
		Addr:      value("LUMINA_ADDR", defaultAddr),
		DBPath:    value("LUMINA_DB", defaultDBPath),
		MasterKey: value("LUMINA_MCP_KEY", defaultMasterKey),
		EnvFile:   envFile,
		EnvLoaded: loaded,
	}, nil
}

func readEnvFile(path string) (map[string]string, bool, error) {
	file, err := os.Open(path)
	if errors.Is(err, os.ErrNotExist) {
		return map[string]string{}, false, nil
	}
	if err != nil {
		return nil, false, err
	}
	defer file.Close()

	values := make(map[string]string)
	scanner := bufio.NewScanner(file)
	for lineNumber := 1; scanner.Scan(); lineNumber++ {
		key, value, ok, err := parseLine(scanner.Text())
		if err != nil {
			return nil, false, fmt.Errorf("line %d: %w", lineNumber, err)
		}
		if ok {
			values[key] = value
		}
	}
	if err := scanner.Err(); err != nil {
		return nil, false, err
	}
	return values, true, nil
}

func parseLine(line string) (string, string, bool, error) {
	line = strings.TrimSpace(strings.TrimPrefix(line, "\uFEFF"))
	if line == "" || strings.HasPrefix(line, "#") {
		return "", "", false, nil
	}
	line = strings.TrimSpace(strings.TrimPrefix(line, "export "))
	key, value, found := strings.Cut(line, "=")
	key = strings.TrimSpace(key)
	if !found || !validKey(key) {
		return "", "", false, errors.New("expected NAME=value")
	}

	value = strings.TrimSpace(value)
	if len(value) >= 2 && value[0] == '\'' && value[len(value)-1] == '\'' {
		return key, value[1 : len(value)-1], true, nil
	}
	if len(value) >= 2 && value[0] == '"' && value[len(value)-1] == '"' {
		unquoted, err := strconv.Unquote(value)
		if err != nil {
			return "", "", false, fmt.Errorf("invalid quoted value: %w", err)
		}
		return key, unquoted, true, nil
	}
	if comment := strings.Index(value, " #"); comment >= 0 {
		value = strings.TrimSpace(value[:comment])
	}
	return key, value, true, nil
}

func validKey(key string) bool {
	if key == "" {
		return false
	}
	for i, char := range key {
		if (char >= 'A' && char <= 'Z') || (char >= 'a' && char <= 'z') || char == '_' || (i > 0 && char >= '0' && char <= '9') {
			continue
		}
		return false
	}
	return true
}
