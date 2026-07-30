package generate

import "testing"

func TestValidateModelFeature(t *testing.T) {
	if err := validateModelFeature("volcengine", "doubao-seedream-4-5-251128", FeatureStream); err != nil {
		t.Fatal(err)
	}
	if err := validateModelFeature("volcengine", "doubao-seedream-5-0-pro-260628", FeatureStream); err == nil || err.Error() != "该模型不可用此功能" {
		t.Fatalf("unexpected error: %v", err)
	}
}
