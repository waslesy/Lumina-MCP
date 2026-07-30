package domain

type Provider struct {
	ID             int64
	Name           string
	ProviderType   string
	BaseURL        string
	APIKey         string
	QuotaLimit     int
	QuotaUsed      int
	IsActive       bool
	Models         []string
	ModelsProvided bool
	DeletedAt      *string
}

type ProviderInput struct {
	Name         string    `json:"name"`
	ProviderType string    `json:"provider_type"`
	BaseURL      string    `json:"base_url"`
	APIKey       string    `json:"api_key"`
	IsActive     *bool     `json:"is_active"`
	Models       *[]string `json:"models"`
}

type Model struct {
	ID            int64   `json:"record_id"`
	ChannelID     int64   `json:"channel_id"`
	Channel       string  `json:"channel"`
	ChannelName   string  `json:"channel_name"`
	ModelID       string  `json:"model_id"`
	Alias         *string `json:"alias"`
	UsingAlias    bool    `json:"using_alias"`
	EffectiveName string  `json:"effective_model_name"`
	EffectiveID   string  `json:"id"`
	Source        string  `json:"source"`
	Enabled       bool    `json:"enabled"`
	Available     bool    `json:"available"`
	DeletedAt     *string `json:"deleted_at,omitempty"`
}

type GenerateInput struct {
	Prompt         string
	ProviderID     *int64
	Model          string
	Size           string
	ResponseFormat string
	Feature        string
}

type GenerateResult struct {
	URL      string `json:"url"`
	Model    string `json:"model"`
	Size     string `json:"size"`
	Provider string `json:"provider"`
}
