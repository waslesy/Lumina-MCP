package mcpserver

import "testing"

func TestGenerateImageRequiresModelID(t *testing.T) {
	if err := validateGenerateImageInput(&GenerateImageInput{Prompt: "a cat"}); err == nil || err.Error() != "model ID 为必填参数" {
		t.Fatalf("unexpected error: %v", err)
	}
	if err := validateGenerateImageInput(&GenerateImageInput{Prompt: "a cat", Model: "flux"}); err != nil {
		t.Fatal(err)
	}
}
