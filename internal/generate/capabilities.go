package generate

import (
	"errors"
	"strings"
)

const (
	FeatureGenerate             = "generate"
	FeatureSequentialGeneration = "sequential_generation"
	FeatureStream               = "stream"
	FeatureWebSearch            = "web_search"
)

// advancedModelCapabilities only lists documented, model-specific features.
// Basic text-to-image generation is allowed for every model selected in a
// configured provider; all advanced features require an explicit allowlist.
var advancedModelCapabilities = map[string]map[string]map[string]bool{
	"volcengine": {
		"doubao-seedream-5-0-lite-260628": {
			FeatureSequentialGeneration: true,
			FeatureStream:               true,
			FeatureWebSearch:            true,
		},
		"doubao-seedream-4-5-251128": {
			FeatureSequentialGeneration: true,
			FeatureStream:               true,
		},
		"doubao-seedream-4-0-250828": {
			FeatureSequentialGeneration: true,
			FeatureStream:               true,
		},
	},
}

func validateModelFeature(providerType, model, feature string) error {
	feature = strings.TrimSpace(feature)
	if feature == "" || feature == FeatureGenerate {
		return nil
	}
	for configuredModel, features := range advancedModelCapabilities[providerType] {
		if strings.EqualFold(configuredModel, model) && features[feature] {
			return nil
		}
	}
	return errors.New("该模型不可用此功能")
}
