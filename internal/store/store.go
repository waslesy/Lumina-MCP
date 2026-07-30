package store

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"unicode"

	"github.com/waslesy/lumina-mcp/internal/domain"
	_ "modernc.org/sqlite"
)

var ErrNotFound = errors.New("provider not found")
var ErrConflict = errors.New("resource already exists")

type Store struct {
	db *sql.DB
}

func Open(path string) (*Store, error) {
	db, err := sql.Open("sqlite", path+"?_pragma=busy_timeout(5000)&_pragma=journal_mode(WAL)&_pragma=foreign_keys(1)")
	if err != nil {
		return nil, err
	}
	db.SetMaxOpenConns(1)
	s := &Store{db: db}
	if err := s.migrate(context.Background()); err != nil {
		db.Close()
		return nil, err
	}
	return s, nil
}

func (s *Store) Close() error { return s.db.Close() }

func (s *Store) migrate(ctx context.Context) error {
	items, err := s.preflightProviderMigration(ctx)
	if err != nil {
		return err
	}
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer tx.Rollback()
	if _, err := tx.ExecContext(ctx, `
		CREATE TABLE IF NOT EXISTS provider (
			id INTEGER PRIMARY KEY AUTOINCREMENT,
			name TEXT NOT NULL,
			provider_type TEXT NOT NULL,
			base_url TEXT NOT NULL,
			api_key TEXT NOT NULL,
			quota_limit INTEGER NOT NULL DEFAULT 100,
			quota_used INTEGER NOT NULL DEFAULT 0,
			is_active BOOLEAN NOT NULL DEFAULT 1,
			models TEXT NOT NULL DEFAULT '[]',
			channel_key TEXT,
			deleted_at TEXT,
			name_key TEXT
		)`); err != nil {
		return err
	}
	for _, stmt := range []string{
		`ALTER TABLE provider ADD COLUMN channel_key TEXT`,
		`ALTER TABLE provider ADD COLUMN deleted_at TEXT`,
		`ALTER TABLE provider ADD COLUMN name_key TEXT`,
		`CREATE TABLE IF NOT EXISTS model (id INTEGER PRIMARY KEY AUTOINCREMENT, channel_id INTEGER NOT NULL REFERENCES provider(id), model_id TEXT NOT NULL, model_alias TEXT, source TEXT NOT NULL DEFAULT 'manual', enabled BOOLEAN NOT NULL DEFAULT 1, deleted_at TEXT, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, UNIQUE(channel_id, model_id))`,
		`CREATE UNIQUE INDEX IF NOT EXISTS model_effective_uq ON model(channel_id, COALESCE(NULLIF(trim(model_alias), ''), model_id)) WHERE deleted_at IS NULL AND enabled = 1`,
	} {
		if _, e := tx.ExecContext(ctx, stmt); e != nil && !strings.Contains(e.Error(), "duplicate column") {
			return e
		}
	}
	if _, err := tx.ExecContext(ctx, `CREATE TABLE IF NOT EXISTS migration_notice (kind TEXT PRIMARY KEY, detail TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)`); err != nil {
		return err
	}
	if _, err := tx.ExecContext(ctx, `DROP INDEX IF EXISTS provider_channel_key_uq`); err != nil {
		return err
	}
	if _, err := tx.ExecContext(ctx, `DROP INDEX IF EXISTS provider_name_uq`); err != nil {
		return err
	}
	if _, err := tx.ExecContext(ctx, `CREATE UNIQUE INDEX IF NOT EXISTS provider_name_key_uq ON provider(name_key) WHERE deleted_at IS NULL`); err != nil {
		return err
	}
	normalized := false
	for _, item := range items {
		if item.active {
			if _, err := tx.ExecContext(ctx, `UPDATE provider SET name=?,channel_key=?,name_key=? WHERE id=?`, item.next, item.next, item.key, item.id); err != nil {
				return err
			}
			normalized = normalized || item.old != item.next
			continue
		}
		if _, err := tx.ExecContext(ctx, `UPDATE provider SET channel_key=name,name_key=? WHERE id=?`, item.key, item.id); err != nil {
			return err
		}
	}
	if normalized {
		if _, err := tx.ExecContext(ctx, `INSERT INTO migration_notice(kind,detail) VALUES('provider_name_normalized','legacy provider names normalized') ON CONFLICT(kind) DO UPDATE SET detail=excluded.detail`); err != nil {
			return err
		}
	}
	// Backfill legacy JSON model lists.
	rows, err := tx.QueryContext(ctx, `SELECT id,models FROM provider WHERE deleted_at IS NULL ORDER BY id`)
	if err != nil {
		return err
	}
	type legacyModels struct {
		id     int64
		models []string
	}
	var legacy []legacyModels
	for rows.Next() {
		var id int64
		var modelsJSON string
		if err := rows.Scan(&id, &modelsJSON); err != nil {
			return err
		}
		var models []string
		if err := json.Unmarshal([]byte(modelsJSON), &models); err != nil {
			return fmt.Errorf("decode models for provider %d: %w", id, err)
		}
		legacy = append(legacy, legacyModels{id: id, models: models})
	}
	if err := rows.Close(); err != nil {
		return err
	}
	if err := rows.Err(); err != nil {
		return err
	}
	for _, provider := range legacy {
		for _, modelID := range provider.models {
			modelID = strings.TrimSpace(modelID)
			if modelID == "" {
				continue
			}
			if _, err := tx.ExecContext(ctx, `INSERT OR IGNORE INTO model(channel_id,model_id,source) VALUES(?,?,?)`, provider.id, modelID, "manual"); err != nil {
				return err
			}
		}
	}
	return tx.Commit()
}

func legacyProviderName(name string) string {
	var b strings.Builder
	previousSeparator := false
	for _, r := range name {
		if unicode.IsSpace(r) || r == '/' || r == '\\' {
			if !previousSeparator {
				b.WriteByte('_')
				previousSeparator = true
			}
			continue
		}
		previousSeparator = false
		b.WriteRune(r)
	}
	return b.String()
}

type providerMigrationItem struct {
	id             int64
	old, next, key string
	active         bool
}

func (s *Store) preflightProviderMigration(ctx context.Context) ([]providerMigrationItem, error) {
	var table string
	err := s.db.QueryRowContext(ctx, `SELECT name FROM sqlite_master WHERE type='table' AND name='provider'`).Scan(&table)
	if errors.Is(err, sql.ErrNoRows) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	rows, err := s.db.QueryContext(ctx, `PRAGMA table_info(provider)`)
	if err != nil {
		return nil, err
	}
	hasDeletedAt := false
	for rows.Next() {
		var cid int
		var name, typ string
		var notNull, pk int
		var defaultValue any
		if err := rows.Scan(&cid, &name, &typ, &notNull, &defaultValue, &pk); err != nil {
			rows.Close()
			return nil, err
		}
		if name == "deleted_at" {
			hasDeletedAt = true
		}
	}
	if err := rows.Close(); err != nil {
		return nil, err
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	query := `SELECT id,name`
	if hasDeletedAt {
		query += `,deleted_at`
	}
	query += ` FROM provider ORDER BY id`
	rows, err = s.db.QueryContext(ctx, query)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var items []providerMigrationItem
	seen := map[string]providerMigrationItem{}
	for rows.Next() {
		var item providerMigrationItem
		if hasDeletedAt {
			var deletedAt sql.NullString
			if err := rows.Scan(&item.id, &item.old, &deletedAt); err != nil {
				return nil, err
			}
			item.active = !deletedAt.Valid
		} else {
			if err := rows.Scan(&item.id, &item.old); err != nil {
				return nil, err
			}
			item.active = true
		}
		item.next = item.old
		if !item.active {
			item.key = providerNameKey(item.old)
			items = append(items, item)
			continue
		}
		item.next = legacyProviderName(item.old)
		if err := ValidateProviderName(item.next); err != nil {
			return nil, fmt.Errorf("migration blocked for provider %d %q -> %q: %w", item.id, item.old, item.next, err)
		}
		item.key = providerNameKey(item.next)
		if prior, ok := seen[item.key]; ok {
			detail := fmt.Sprintf("provider %d %q -> %q conflicts with provider %d %q -> %q", item.id, item.old, item.next, prior.id, prior.old, prior.next)
			return nil, fmt.Errorf("migration blocked: %s; resolve provider names manually", detail)
		}
		seen[item.key] = item
		items = append(items, item)
	}
	return items, rows.Err()
}

func (s *Store) ListProviders(ctx context.Context, activeOnly bool) ([]domain.Provider, error) {
	query := `SELECT id, name, provider_type, base_url, api_key, quota_limit, quota_used, is_active, models FROM provider WHERE deleted_at IS NULL`
	if activeOnly {
		query += ` AND is_active = 1`
	}
	query += ` ORDER BY id`
	rows, err := s.db.QueryContext(ctx, query)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	providers := make([]domain.Provider, 0)
	for rows.Next() {
		p, err := scanProvider(rows)
		if err != nil {
			return nil, err
		}
		providers = append(providers, p)
	}
	return providers, rows.Err()
}

func (s *Store) GetProvider(ctx context.Context, id int64) (domain.Provider, error) {
	row := s.db.QueryRowContext(ctx, `SELECT id, name, provider_type, base_url, api_key, quota_limit, quota_used, is_active, models FROM provider WHERE id = ? AND deleted_at IS NULL`, id)
	p, err := scanProvider(row)
	if errors.Is(err, sql.ErrNoRows) {
		return domain.Provider{}, ErrNotFound
	}
	return p, err
}

func (s *Store) CreateProvider(ctx context.Context, p domain.Provider) (domain.Provider, error) {
	if err := ValidateProviderName(p.Name); err != nil {
		return domain.Provider{}, err
	}
	p.Name = strings.TrimSpace(p.Name)
	models, err := json.Marshal(p.Models)
	if err != nil {
		return domain.Provider{}, err
	}
	res, err := s.db.ExecContext(ctx, `INSERT INTO provider (name, provider_type, base_url, api_key, quota_limit, quota_used, is_active, models, channel_key, name_key) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
		p.Name, p.ProviderType, p.BaseURL, p.APIKey, p.QuotaLimit, p.QuotaUsed, p.IsActive, string(models), p.Name, providerNameKey(p.Name))
	if err != nil {
		if strings.Contains(strings.ToLower(err.Error()), "unique") {
			return domain.Provider{}, ErrConflict
		}
		return domain.Provider{}, err
	}
	id, err := res.LastInsertId()
	if err != nil {
		return domain.Provider{}, err
	}
	for _, m := range p.Models {
		_, _ = s.db.ExecContext(ctx, `INSERT OR IGNORE INTO model(channel_id,model_id) VALUES(?,?)`, id, strings.TrimSpace(m))
	}
	if _, e := s.db.ExecContext(ctx, `UPDATE model SET deleted_at=CURRENT_TIMESTAMP, enabled=0, updated_at=CURRENT_TIMESTAMP WHERE channel_id=? AND deleted_at IS NULL AND model_id NOT IN (SELECT value FROM json_each(?))`, id, string(models)); e != nil {
		return domain.Provider{}, e
	}
	return s.GetProvider(ctx, id)
}

func (s *Store) UpdateProvider(ctx context.Context, id int64, p domain.Provider) (domain.Provider, error) {
	if err := ValidateProviderName(p.Name); err != nil {
		return domain.Provider{}, err
	}
	p.Name = strings.TrimSpace(p.Name)
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return domain.Provider{}, err
	}
	defer tx.Rollback()
	res, err := tx.ExecContext(ctx, `UPDATE provider SET name = ?, provider_type = ?, base_url = ?, api_key = ?, is_active = ?, channel_key = ?, name_key = ? WHERE id = ? AND deleted_at IS NULL`,
		p.Name, p.ProviderType, p.BaseURL, p.APIKey, p.IsActive, p.Name, providerNameKey(p.Name), id)
	if err != nil {
		if strings.Contains(strings.ToLower(err.Error()), "unique") {
			return domain.Provider{}, ErrConflict
		}
		return domain.Provider{}, err
	}
	if n, _ := res.RowsAffected(); n == 0 {
		return domain.Provider{}, ErrNotFound
	}
	if err := tx.Commit(); err != nil {
		return domain.Provider{}, err
	}
	return s.GetProvider(ctx, id)
}

func (s *Store) IncrementUsage(ctx context.Context, id int64) error {
	_, err := s.db.ExecContext(ctx, `UPDATE provider SET quota_used = quota_used + 1 WHERE id = ?`, id)
	return err
}

func (s *Store) DeleteProvider(ctx context.Context, id int64) error {
	res, err := s.db.ExecContext(ctx, `UPDATE provider SET deleted_at = CURRENT_TIMESTAMP, is_active = 0 WHERE id = ? AND deleted_at IS NULL`, id)
	if err != nil {
		return err
	}
	if n, _ := res.RowsAffected(); n == 0 {
		return ErrNotFound
	}
	return nil
}

func (s *Store) ListAvailableModels(ctx context.Context) ([]domain.Model, error) {
	rows, err := s.db.QueryContext(ctx, `SELECT m.id,m.channel_id,p.name,p.name,m.model_id,m.model_alias,m.source,m.enabled,m.deleted_at FROM model m JOIN provider p ON p.id=m.channel_id WHERE p.deleted_at IS NULL AND p.is_active=1 AND m.deleted_at IS NULL AND m.enabled=1 ORDER BY p.id,m.id`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []domain.Model
	for rows.Next() {
		var m domain.Model
		var alias, del sql.NullString
		if err := rows.Scan(&m.ID, &m.ChannelID, &m.Channel, &m.ChannelName, &m.ModelID, &alias, &m.Source, &m.Enabled, &del); err != nil {
			return nil, err
		}
		if alias.Valid && strings.TrimSpace(alias.String) != "" {
			a := alias.String
			m.Alias = &a
			m.UsingAlias = true
		}
		m.EffectiveName = m.ModelID
		if m.Alias != nil {
			m.EffectiveName = *m.Alias
		}
		m.EffectiveID = m.Channel + "/" + m.EffectiveName
		m.Available = true
		out = append(out, m)
	}
	return out, rows.Err()
}

func (s *Store) ListModels(ctx context.Context) ([]domain.Model, error) {
	rows, err := s.db.QueryContext(ctx, `SELECT m.id,m.channel_id,p.name,p.name,m.model_id,m.model_alias,m.source,m.enabled,m.deleted_at,p.is_active,p.deleted_at FROM model m JOIN provider p ON p.id=m.channel_id ORDER BY p.id,m.id`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []domain.Model
	for rows.Next() {
		var m domain.Model
		var alias, modelDeleted, channelDeleted sql.NullString
		var channelEnabled bool
		if err := rows.Scan(&m.ID, &m.ChannelID, &m.Channel, &m.ChannelName, &m.ModelID, &alias, &m.Source, &m.Enabled, &modelDeleted, &channelEnabled, &channelDeleted); err != nil {
			return nil, err
		}
		if alias.Valid && strings.TrimSpace(alias.String) != "" {
			a := strings.TrimSpace(alias.String)
			m.Alias = &a
			m.UsingAlias = true
		}
		m.EffectiveName = m.ModelID
		if m.Alias != nil {
			m.EffectiveName = *m.Alias
		}
		m.EffectiveID = m.Channel + "/" + m.EffectiveName
		if modelDeleted.Valid {
			v := modelDeleted.String
			m.DeletedAt = &v
		}
		m.Available = m.Enabled && m.DeletedAt == nil && channelEnabled && !channelDeleted.Valid
		out = append(out, m)
	}
	return out, rows.Err()
}

func (s *Store) CreateModel(ctx context.Context, channelID int64, modelID string, alias *string, source string, enabled bool) (domain.Model, error) {
	if _, err := s.GetProvider(ctx, channelID); err != nil {
		return domain.Model{}, err
	}
	modelID = strings.TrimSpace(modelID)
	if strings.TrimSpace(source) == "" {
		source = "manual"
	}
	if modelID == "" {
		return domain.Model{}, errors.New("model_id is required")
	}
	if alias != nil {
		v := strings.TrimSpace(*alias)
		if v == "" {
			alias = nil
		} else {
			*alias = v
		}
	}
	_, err := s.db.ExecContext(ctx, `INSERT INTO model(channel_id,model_id,model_alias,source,enabled,deleted_at) VALUES(?,?,?,?,?,NULL) ON CONFLICT(channel_id,model_id) DO UPDATE SET model_alias=excluded.model_alias,source=excluded.source,enabled=excluded.enabled,deleted_at=NULL,updated_at=CURRENT_TIMESTAMP`, channelID, modelID, alias, source, enabled)
	if err != nil {
		if strings.Contains(err.Error(), "UNIQUE") {
			return domain.Model{}, ErrConflict
		}
		return domain.Model{}, err
	}
	row := s.db.QueryRowContext(ctx, `SELECT id FROM model WHERE channel_id=? AND model_id=?`, channelID, modelID)
	var id int64
	if err := row.Scan(&id); err != nil {
		return domain.Model{}, err
	}
	return s.GetModelByRecordID(ctx, id)
}

func (s *Store) GetModelByRecordID(ctx context.Context, id int64) (domain.Model, error) {
	row := s.db.QueryRowContext(ctx, `SELECT m.id,m.channel_id,p.name,p.name,m.model_id,m.model_alias,m.source,m.enabled,m.deleted_at,p.is_active,p.deleted_at FROM model m JOIN provider p ON p.id=m.channel_id WHERE m.id=?`, id)
	var m domain.Model
	var alias, modelDeleted, channelDeleted sql.NullString
	var channelEnabled bool
	if err := row.Scan(&m.ID, &m.ChannelID, &m.Channel, &m.ChannelName, &m.ModelID, &alias, &m.Source, &m.Enabled, &modelDeleted, &channelEnabled, &channelDeleted); err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return domain.Model{}, ErrNotFound
		}
		return m, err
	}
	if alias.Valid && strings.TrimSpace(alias.String) != "" {
		a := strings.TrimSpace(alias.String)
		m.Alias = &a
		m.UsingAlias = true
	}
	m.EffectiveName = m.ModelID
	if m.Alias != nil {
		m.EffectiveName = *m.Alias
	}
	m.EffectiveID = m.Channel + "/" + m.EffectiveName
	if modelDeleted.Valid {
		v := modelDeleted.String
		m.DeletedAt = &v
	}
	m.Available = m.Enabled && m.DeletedAt == nil && channelEnabled && !channelDeleted.Valid
	return m, nil
}

func (s *Store) UpdateModel(ctx context.Context, id int64, alias *string, enabled bool) error {
	if alias != nil {
		v := strings.TrimSpace(*alias)
		if v == "" {
			alias = nil
		} else {
			*alias = v
		}
	}
	res, err := s.db.ExecContext(ctx, `UPDATE model SET model_alias=?,enabled=?,updated_at=CURRENT_TIMESTAMP WHERE id=? AND deleted_at IS NULL`, alias, enabled, id)
	if err != nil && strings.Contains(err.Error(), "UNIQUE") {
		return ErrConflict
	}
	if err == nil {
		if n, _ := res.RowsAffected(); n == 0 {
			return ErrNotFound
		}
	}
	return err
}
func (s *Store) DeleteModel(ctx context.Context, id int64) error {
	res, e := s.db.ExecContext(ctx, `UPDATE model SET deleted_at=CURRENT_TIMESTAMP,enabled=0,updated_at=CURRENT_TIMESTAMP WHERE id=? AND deleted_at IS NULL`, id)
	if e != nil {
		return e
	}
	n, _ := res.RowsAffected()
	if n == 0 {
		return ErrNotFound
	}
	return nil
}
func (s *Store) RestoreModel(ctx context.Context, id int64) error {
	var channelID int64
	if err := s.db.QueryRowContext(ctx, `SELECT channel_id FROM model WHERE id=?`, id).Scan(&channelID); err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return ErrNotFound
		}
		return err
	}
	if _, err := s.GetProvider(ctx, channelID); err != nil {
		return err
	}
	res, e := s.db.ExecContext(ctx, `UPDATE model SET deleted_at=NULL,enabled=1,updated_at=CURRENT_TIMESTAMP WHERE id=? AND deleted_at IS NOT NULL`, id)
	if e != nil && strings.Contains(e.Error(), "UNIQUE") {
		return ErrConflict
	}
	if e == nil {
		if n, _ := res.RowsAffected(); n == 0 {
			return ErrNotFound
		}
	}
	return e
}

func (s *Store) ResolveModel(ctx context.Context, external string) (domain.Provider, string, error) {
	parts := strings.SplitN(strings.TrimSpace(external), "/", 2)
	if len(parts) != 2 || strings.TrimSpace(parts[0]) == "" || strings.TrimSpace(parts[1]) == "" {
		return domain.Provider{}, "", errors.New("model identifier must use channel/model format; call list_available_models first")
	}
	row := s.db.QueryRowContext(ctx, `SELECT p.id,p.name,p.provider_type,p.base_url,p.api_key,p.quota_limit,p.quota_used,p.is_active,p.models,m.model_id FROM model m JOIN provider p ON p.id=m.channel_id WHERE p.name_key=? AND COALESCE(NULLIF(trim(m.model_alias),''),m.model_id)=? AND p.deleted_at IS NULL AND p.is_active=1 AND m.deleted_at IS NULL AND m.enabled=1`, providerNameKey(parts[0]), parts[1])
	var p domain.Provider
	var models, real string
	if err := row.Scan(&p.ID, &p.Name, &p.ProviderType, &p.BaseURL, &p.APIKey, &p.QuotaLimit, &p.QuotaUsed, &p.IsActive, &models, &real); err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return domain.Provider{}, "", errors.New("渠道或模型不存在、不可用、已禁用或已删除；请先调用 list_available_models")
		}
		return p, "", err
	}
	_ = json.Unmarshal([]byte(models), &p.Models)
	return p, real, nil
}

func (s *Store) ResolveModelForProvider(ctx context.Context, providerID int64, external string) (domain.Provider, string, error) {
	p, err := s.GetProvider(ctx, providerID)
	if err != nil {
		return domain.Provider{}, "", err
	}
	if !p.IsActive {
		return domain.Provider{}, "", errors.New("selected provider is disabled")
	}
	name := strings.TrimSpace(external)
	if i := strings.IndexByte(name, '/'); i >= 0 {
		if providerNameKey(name[:i]) != providerNameKey(p.Name) {
			return domain.Provider{}, "", errors.New("provider_id conflicts with channel in model identifier")
		}
		name = strings.TrimSpace(name[i+1:])
	}
	if name == "" {
		return domain.Provider{}, "", errors.New("model is required")
	}
	row := s.db.QueryRowContext(ctx, `SELECT m.model_id FROM model m WHERE m.channel_id=? AND COALESCE(NULLIF(trim(m.model_alias),''),m.model_id)=? AND m.deleted_at IS NULL AND m.enabled=1`, providerID, name)
	var real string
	if err := row.Scan(&real); err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return domain.Provider{}, "", errors.New("model is not enabled for the selected provider")
		}
		return domain.Provider{}, "", err
	}
	return p, real, nil
}

type scanner interface {
	Scan(...any) error
}

func scanProvider(s scanner) (domain.Provider, error) {
	var p domain.Provider
	var models string
	if err := s.Scan(&p.ID, &p.Name, &p.ProviderType, &p.BaseURL, &p.APIKey, &p.QuotaLimit, &p.QuotaUsed, &p.IsActive, &models); err != nil {
		return domain.Provider{}, err
	}
	if err := json.Unmarshal([]byte(models), &p.Models); err != nil {
		return domain.Provider{}, fmt.Errorf("decode models for provider %d: %w", p.ID, err)
	}
	if p.Models == nil {
		p.Models = []string{}
	}
	return p, nil
}

func ValidateInput(in domain.ProviderInput) error {
	if err := ValidateProviderName(in.Name); err != nil {
		return err
	}
	switch in.ProviderType {
	case "openai", "gitee", "volcengine", "qianfan", "aliyun", "hunyuan",
		"siliconflow", "xai", "gemini", "openrouter", "together", "stability",
		"replicate", "fal", "novelai", "pollinations", "newapi":
	default:
		return errors.New("不支持的渠道类型")
	}
	return nil
}

func ValidateProviderName(name string) error {
	if strings.TrimSpace(name) == "" {
		return errors.New("渠道名称不能为空")
	}
	for _, r := range name {
		if unicode.IsSpace(r) || r == '/' || r == '\\' {
			return errors.New("渠道名称不能包含空格、斜杠或反斜杠")
		}
	}
	return nil
}

func providerNameKey(name string) string {
	name = strings.TrimSpace(name)
	var b strings.Builder
	for _, r := range name {
		folded := unicode.ToLower(r)
		for candidate := unicode.SimpleFold(r); candidate != r; candidate = unicode.SimpleFold(candidate) {
			lower := unicode.ToLower(candidate)
			if lower < folded {
				folded = lower
			}
		}
		b.WriteRune(folded)
	}
	return b.String()
}
