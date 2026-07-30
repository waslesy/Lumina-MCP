package store

import (
	"context"
	"database/sql"
	"fmt"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/waslesy/lumina-mcp/internal/domain"
)

func TestModelAliasesAreChannelScoped(t *testing.T) {
	s, err := Open(filepath.Join(t.TempDir(), "models.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	ctx := context.Background()
	a, err := s.CreateProvider(ctx, domain.Provider{Name: "OpenAI", ProviderType: "openai", BaseURL: "https://example.test", IsActive: true, Models: []string{"real-a"}})
	if err != nil {
		t.Fatal(err)
	}
	b, err := s.CreateProvider(ctx, domain.Provider{Name: "OpenRouter", ProviderType: "openrouter", BaseURL: "https://example.test", IsActive: true, Models: []string{"real-a"}})
	if err != nil {
		t.Fatal(err)
	}
	if a.ID == b.ID {
		t.Fatal("providers should be distinct")
	}
	ms, err := s.ListAvailableModels(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if len(ms) != 2 || ms[0].EffectiveID == ms[1].EffectiveID {
		t.Fatalf("unexpected models: %+v", ms)
	}
	alias := "friendly"
	if err := s.UpdateModel(ctx, ms[0].ID, &alias, true); err != nil {
		t.Fatal(err)
	}
	p, real, err := s.ResolveModel(ctx, ms[0].Channel+"/friendly")
	if err != nil || real != "real-a" || p.ID != ms[0].ChannelID {
		t.Fatalf("resolve alias: %v %q %+v", err, real, p)
	}
	if _, _, err := s.ResolveModel(ctx, "real-a"); err == nil {
		t.Fatal("bare model should be rejected")
	}
}

func TestProviderAndEffectiveNamesAreUnique(t *testing.T) {
	s, err := Open(filepath.Join(t.TempDir(), "unique.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	ctx := context.Background()
	p, err := s.CreateProvider(ctx, domain.Provider{Name: "Channel", ProviderType: "openai", BaseURL: "https://example.test", IsActive: true, Models: []string{"model-a", "model-b"}})
	if err != nil {
		t.Fatal(err)
	}
	if _, err = s.CreateProvider(ctx, domain.Provider{Name: " channel ", ProviderType: "openai", BaseURL: "https://example.test", IsActive: true}); err == nil {
		t.Fatal("duplicate display name accepted")
	}
	ms, err := s.ListAvailableModels(ctx)
	if err != nil {
		t.Fatal(err)
	}
	var a domain.Model
	for _, m := range ms {
		if m.ChannelID == p.ID && m.ModelID == "model-a" {
			a = m
		}
	}
	alias := "model-b"
	if err = s.UpdateModel(ctx, a.ID, &alias, true); err == nil {
		t.Fatal("alias/model_id effective-name conflict accepted")
	}
}

func TestProviderNameIsTheOnlyModelChannelAndRenameUpdatesRouting(t *testing.T) {
	s, err := Open(filepath.Join(t.TempDir(), "rename.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	ctx := context.Background()
	p, err := s.CreateProvider(ctx, domain.Provider{Name: "阿里云", ProviderType: "openai", BaseURL: "https://example.test", IsActive: true, Models: []string{"Qwen-Image"}})
	if err != nil {
		t.Fatal(err)
	}
	models, _ := s.ListAvailableModels(ctx)
	if len(models) != 1 || models[0].EffectiveID != "阿里云/Qwen-Image" {
		t.Fatalf("models=%+v", models)
	}
	updated, err := s.UpdateProvider(ctx, p.ID, domain.Provider{Name: "阿里云新", ProviderType: "openai", BaseURL: p.BaseURL, IsActive: true, Models: []string{"Qwen-Image"}})
	if err != nil || updated.ID != p.ID {
		t.Fatalf("rename=%+v err=%v", updated, err)
	}
	if _, _, err := s.ResolveModel(ctx, "阿里云/Qwen-Image"); err == nil {
		t.Fatal("old name still routes")
	}
	if _, real, err := s.ResolveModel(ctx, "阿里云新/Qwen-Image"); err != nil || real != "Qwen-Image" {
		t.Fatalf("new name route %q %v", real, err)
	}
}

func TestDeletedProviderIsNotReadableOrListable(t *testing.T) {
	s, err := Open(filepath.Join(t.TempDir(), "deleted.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	ctx := context.Background()
	p, err := s.CreateProvider(ctx, domain.Provider{Name: "DeleteMe", ProviderType: "openai", BaseURL: "https://example.test", IsActive: true, Models: []string{"m"}})
	if err != nil {
		t.Fatal(err)
	}
	if err = s.DeleteProvider(ctx, p.ID); err != nil {
		t.Fatal(err)
	}
	if _, err = s.GetProvider(ctx, p.ID); err != ErrNotFound {
		t.Fatalf("GetProvider error=%v", err)
	}
	list, err := s.ListProviders(ctx, false)
	if err != nil {
		t.Fatal(err)
	}
	if len(list) != 0 {
		t.Fatalf("deleted provider listed: %+v", list)
	}
	if _, err = s.UpdateProvider(ctx, p.ID, p); err != ErrNotFound {
		t.Fatalf("UpdateProvider error=%v", err)
	}
}

func TestProviderUpdatePreservesModelStateAndExplicitAddRestores(t *testing.T) {
	s, err := Open(filepath.Join(t.TempDir(), "restore.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	ctx := context.Background()
	p, err := s.CreateProvider(ctx, domain.Provider{Name: "Restore", ProviderType: "openai", BaseURL: "https://example.test", IsActive: true, Models: []string{"model-a"}})
	if err != nil {
		t.Fatal(err)
	}
	all, err := s.ListModels(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if err = s.DeleteModel(ctx, all[0].ID); err != nil {
		t.Fatal(err)
	}
	if _, err = s.UpdateProvider(ctx, p.ID, domain.Provider{Name: p.Name, ProviderType: p.ProviderType, BaseURL: "https://changed.example.test", APIKey: "changed", IsActive: true, Models: []string{"model-a"}}); err != nil {
		t.Fatal(err)
	}
	if list, _ := s.ListAvailableModels(ctx); len(list) != 0 {
		t.Fatalf("ordinary provider edit restored model: %+v", list)
	}
	if _, err = s.CreateModel(ctx, p.ID, "model-a", nil, "manual", true); err != nil {
		t.Fatal(err)
	}
	list, err := s.ListAvailableModels(ctx)
	if err != nil || len(list) != 1 {
		t.Fatalf("restored models: %v %+v", err, list)
	}
	if _, real, err := s.ResolveModel(ctx, "restore/model-a"); err != nil || real != "model-a" {
		t.Fatalf("route restored model: %v %q", err, real)
	}
	if _, err = s.UpdateProvider(ctx, p.ID, domain.Provider{Name: p.Name, ProviderType: p.ProviderType, BaseURL: p.BaseURL, IsActive: true, Models: []string{"model-a"}}); err != nil {
		t.Fatal(err)
	}
}

func TestProviderUpdatePreservesDisabledModel(t *testing.T) {
	s, err := Open(filepath.Join(t.TempDir(), "disabled.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	ctx := context.Background()
	p, err := s.CreateProvider(ctx, domain.Provider{Name: "Disabled", ProviderType: "openai", BaseURL: "https://example.test", IsActive: true, Models: []string{"m"}})
	if err != nil {
		t.Fatal(err)
	}
	models, _ := s.ListModels(ctx)
	if err = s.UpdateModel(ctx, models[0].ID, nil, false); err != nil {
		t.Fatal(err)
	}
	if _, err = s.UpdateProvider(ctx, p.ID, domain.Provider{Name: p.Name, ProviderType: p.ProviderType, BaseURL: p.BaseURL, APIKey: "new", IsActive: true, Models: []string{"m"}}); err != nil {
		t.Fatal(err)
	}
	available, _ := s.ListAvailableModels(ctx)
	if len(available) != 0 {
		t.Fatalf("disabled model restored: %+v", available)
	}
	record, err := s.GetModelByRecordID(ctx, models[0].ID)
	if err != nil || record.Enabled {
		t.Fatalf("record=%+v err=%v", record, err)
	}
}

func TestLegacyIdentityMigrationKeepsDuplicates(t *testing.T) {
	path := filepath.Join(t.TempDir(), "legacy.db")
	raw, err := sql.Open("sqlite", path)
	if err != nil {
		t.Fatal(err)
	}
	_, err = raw.Exec(`CREATE TABLE provider (id INTEGER PRIMARY KEY AUTOINCREMENT,name TEXT NOT NULL,provider_type TEXT NOT NULL,base_url TEXT NOT NULL,api_key TEXT NOT NULL,quota_limit INTEGER NOT NULL DEFAULT 100,quota_used INTEGER NOT NULL DEFAULT 0,is_active BOOLEAN NOT NULL DEFAULT 1,models TEXT NOT NULL DEFAULT '[]', channel_key TEXT); INSERT INTO provider(name,provider_type,base_url,api_key,models,channel_key) VALUES ('阿里云','openai','https://a','key1','["m1"]','aliyun'),('Other','openai','https://b','key2','["m2"]','other-key');`)
	if err != nil {
		t.Fatal(err)
	}
	raw.Close()
	s, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	providers, err := s.ListProviders(context.Background(), false)
	if err != nil {
		t.Fatal(err)
	}
	if len(providers) != 2 {
		t.Fatalf("providers lost during migration: %d", len(providers))
	}
	if models, err := s.ListAvailableModels(context.Background()); err != nil || models[0].Channel != "阿里云" || models[0].EffectiveID != "阿里云/m1" {
		t.Fatalf("legacy routing not unified: %v %+v", err, models)
	}
	s.Close()
	s, err = Open(path)
	if err != nil {
		t.Fatal(err)
	}
	s.Close()
}

func TestLegacyDuplicateNamesBlockMigrationWithoutRenaming(t *testing.T) {
	path := filepath.Join(t.TempDir(), "duplicate.db")
	raw, err := sql.Open("sqlite", path)
	if err != nil {
		t.Fatal(err)
	}
	_, err = raw.Exec(`CREATE TABLE provider (id INTEGER PRIMARY KEY,name TEXT NOT NULL,provider_type TEXT NOT NULL,base_url TEXT NOT NULL,api_key TEXT NOT NULL,quota_limit INTEGER NOT NULL DEFAULT 100,quota_used INTEGER NOT NULL DEFAULT 0,is_active BOOLEAN NOT NULL DEFAULT 1,models TEXT NOT NULL DEFAULT '[]'); INSERT INTO provider VALUES(1,'Gitee AI','openai','https://a','a',100,0,1,'[]'),(2,'Gitee_AI','openai','https://b','b',100,0,1,'[]');`)
	if err != nil {
		t.Fatal(err)
	}
	raw.Close()
	if _, err = Open(path); err == nil || !strings.Contains(err.Error(), "migration blocked") {
		t.Fatalf("migration error=%v", err)
	}
}

func TestLegacyWhitespaceNamesMigrateToUnderscores(t *testing.T) {
	path := filepath.Join(t.TempDir(), "spaces.db")
	raw, err := sql.Open("sqlite", path)
	if err != nil {
		t.Fatal(err)
	}
	_, err = raw.Exec(`CREATE TABLE provider (id INTEGER PRIMARY KEY,name TEXT NOT NULL,provider_type TEXT NOT NULL,base_url TEXT NOT NULL,api_key TEXT NOT NULL,quota_limit INTEGER NOT NULL DEFAULT 100,quota_used INTEGER NOT NULL DEFAULT 0,is_active BOOLEAN NOT NULL DEFAULT 1,models TEXT NOT NULL DEFAULT '[]'); INSERT INTO provider VALUES(1,'Gitee AI','openai','https://a','a',100,0,1,'["m"]');`)
	if err != nil {
		t.Fatal(err)
	}
	raw.Close()
	s, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	p, err := s.GetProvider(context.Background(), 1)
	if err != nil || p.Name != "Gitee_AI" {
		t.Fatalf("provider=%+v err=%v", p, err)
	}
	models, _ := s.ListAvailableModels(context.Background())
	if len(models) != 1 || models[0].EffectiveID != "Gitee_AI/m" {
		t.Fatalf("models=%+v", models)
	}
}

func TestLegacySlashNamesMigrateToUnderscores(t *testing.T) {
	path := filepath.Join(t.TempDir(), "slash.db")
	raw, err := sql.Open("sqlite", path)
	if err != nil {
		t.Fatal(err)
	}
	_, err = raw.Exec(`CREATE TABLE provider (id INTEGER PRIMARY KEY,name TEXT NOT NULL,provider_type TEXT NOT NULL,base_url TEXT NOT NULL,api_key TEXT NOT NULL,quota_limit INTEGER NOT NULL DEFAULT 100,quota_used INTEGER NOT NULL DEFAULT 0,is_active BOOLEAN NOT NULL DEFAULT 1,models TEXT NOT NULL DEFAULT '[]'); INSERT INTO provider VALUES(1,'A / B','openai','https://a','a',100,0,1,'[]');`)
	if err != nil {
		t.Fatal(err)
	}
	raw.Close()
	s, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	p, _ := s.GetProvider(context.Background(), 1)
	if p.Name != "A_B" {
		t.Fatalf("name=%q", p.Name)
	}
	s.Close()
	s, err = Open(path)
	if err != nil {
		t.Fatal(err)
	}
	s.Close()
}

func TestLegacyNameNormalizationConflictRollsBack(t *testing.T) {
	path := filepath.Join(t.TempDir(), "atomic.db")
	raw, err := sql.Open("sqlite", path)
	if err != nil {
		t.Fatal(err)
	}
	_, err = raw.Exec(`CREATE TABLE provider (id INTEGER PRIMARY KEY,name TEXT NOT NULL,provider_type TEXT NOT NULL,base_url TEXT NOT NULL,api_key TEXT NOT NULL,quota_limit INTEGER NOT NULL DEFAULT 100,quota_used INTEGER NOT NULL DEFAULT 0,is_active BOOLEAN NOT NULL DEFAULT 1,models TEXT NOT NULL DEFAULT '[]'); INSERT INTO provider VALUES(1,'my/provider','openai','https://a','a',100,0,1,'[]'),(2,'my_provider','openai','https://b','b',100,0,1,'[]');`)
	if err != nil {
		t.Fatal(err)
	}
	raw.Close()
	if _, err = Open(path); err == nil {
		t.Fatal("expected normalization conflict")
	}
	raw, err = sql.Open("sqlite", path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	var one, two string
	if err = raw.QueryRow(`SELECT name FROM provider WHERE id=1`).Scan(&one); err != nil {
		t.Fatal(err)
	}
	if err = raw.QueryRow(`SELECT name FROM provider WHERE id=2`).Scan(&two); err != nil {
		t.Fatal(err)
	}
	if one != "my/provider" || two != "my_provider" {
		t.Fatalf("partial migration: %q %q", one, two)
	}
}

func TestFailedLegacyMigrationLeavesSchemaAndDataUnchanged(t *testing.T) {
	path := filepath.Join(t.TempDir(), "unchanged.db")
	raw, err := sql.Open("sqlite", path)
	if err != nil {
		t.Fatal(err)
	}
	_, err = raw.Exec(`
		PRAGMA user_version=42;
		CREATE TABLE provider (id INTEGER PRIMARY KEY,name TEXT NOT NULL,provider_type TEXT NOT NULL,base_url TEXT NOT NULL,api_key TEXT NOT NULL,quota_limit INTEGER NOT NULL DEFAULT 100,quota_used INTEGER NOT NULL DEFAULT 0,is_active BOOLEAN NOT NULL DEFAULT 1,models TEXT NOT NULL DEFAULT '[]',channel_key TEXT);
		CREATE UNIQUE INDEX provider_channel_key_uq ON provider(channel_key);
		INSERT INTO provider VALUES(1,'my/provider','openai','https://a','a',100,0,1,'[]','legacy-one'),(2,'my_provider','openai','https://b','b',100,0,1,'[]','legacy-two');`)
	if err != nil {
		raw.Close()
		t.Fatal(err)
	}
	before := snapshotLegacyDatabase(t, raw)
	raw.Close()

	if _, err := Open(path); err == nil {
		t.Fatal("expected normalization conflict")
	}
	raw, err = sql.Open("sqlite", path)
	if err != nil {
		t.Fatal(err)
	}
	afterFirstFailure := snapshotLegacyDatabase(t, raw)
	raw.Close()
	if !reflect.DeepEqual(before, afterFirstFailure) {
		t.Fatalf("failed migration changed database\nbefore=%#v\nafter=%#v", before, afterFirstFailure)
	}

	if _, err := Open(path); err == nil {
		t.Fatal("expected normalization conflict on retry")
	}
	raw, err = sql.Open("sqlite", path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	afterSecondFailure := snapshotLegacyDatabase(t, raw)
	if !reflect.DeepEqual(before, afterSecondFailure) {
		t.Fatalf("retry changed database\nbefore=%#v\nafter=%#v", before, afterSecondFailure)
	}
}

func TestMigrationTransactionRollsBackDDLOnPostPreflightFailure(t *testing.T) {
	path := filepath.Join(t.TempDir(), "transactional-ddl.db")
	raw, err := sql.Open("sqlite", path)
	if err != nil {
		t.Fatal(err)
	}
	_, err = raw.Exec(`
		PRAGMA user_version=7;
		CREATE TABLE provider (id INTEGER PRIMARY KEY,name TEXT NOT NULL,provider_type TEXT NOT NULL,base_url TEXT NOT NULL,api_key TEXT NOT NULL,quota_limit INTEGER NOT NULL DEFAULT 100,quota_used INTEGER NOT NULL DEFAULT 0,is_active BOOLEAN NOT NULL DEFAULT 1,models TEXT NOT NULL DEFAULT '[]',channel_key TEXT);
		INSERT INTO provider VALUES(1,'Legacy Name','openai','https://a','a',100,0,1,'[]','legacy');
		CREATE TRIGGER provider_update_abort BEFORE UPDATE ON provider BEGIN SELECT RAISE(ABORT, 'forced migration failure'); END;`)
	if err != nil {
		raw.Close()
		t.Fatal(err)
	}
	before := snapshotLegacyDatabase(t, raw)
	raw.Close()
	if _, err := Open(path); err == nil || !strings.Contains(err.Error(), "forced migration failure") {
		t.Fatalf("migration error=%v", err)
	}
	raw, err = sql.Open("sqlite", path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	after := snapshotLegacyDatabase(t, raw)
	if !reflect.DeepEqual(before, after) {
		t.Fatalf("transactional DDL was not rolled back\nbefore=%#v\nafter=%#v", before, after)
	}
}

func TestLegacyUnicodeCaseConflictUsesProviderNameKey(t *testing.T) {
	if providerNameKey("Ä") != "ä" || providerNameKey("Ä") != providerNameKey("ä") || providerNameKey("Ö") != providerNameKey("ö") {
		t.Fatal("Unicode comparison keys do not fold case consistently")
	}
	path := filepath.Join(t.TempDir(), "unicode-conflict.db")
	raw, err := sql.Open("sqlite", path)
	if err != nil {
		t.Fatal(err)
	}
	_, err = raw.Exec(`CREATE TABLE provider (id INTEGER PRIMARY KEY,name TEXT NOT NULL,provider_type TEXT NOT NULL,base_url TEXT NOT NULL,api_key TEXT NOT NULL,quota_limit INTEGER NOT NULL DEFAULT 100,quota_used INTEGER NOT NULL DEFAULT 0,is_active BOOLEAN NOT NULL DEFAULT 1,models TEXT NOT NULL DEFAULT '[]'); INSERT INTO provider VALUES(1,'Ä','openai','https://a','a',100,0,1,'[]'),(2,'ä','openai','https://b','b',100,0,1,'[]');`)
	raw.Close()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Open(path); err == nil || !strings.Contains(err.Error(), "migration blocked") {
		t.Fatalf("migration error=%v", err)
	}
}

type legacyDatabaseSnapshot struct {
	UserVersion int
	Objects     []string
	Columns     []string
	Providers   []string
}

func snapshotLegacyDatabase(t *testing.T, db *sql.DB) legacyDatabaseSnapshot {
	t.Helper()
	var snapshot legacyDatabaseSnapshot
	if err := db.QueryRow(`PRAGMA user_version`).Scan(&snapshot.UserVersion); err != nil {
		t.Fatal(err)
	}
	objects, err := db.Query(`SELECT type,name,tbl_name,COALESCE(sql,'') FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' ORDER BY type,name`)
	if err != nil {
		t.Fatal(err)
	}
	for objects.Next() {
		var typ, name, table, statement string
		if err := objects.Scan(&typ, &name, &table, &statement); err != nil {
			objects.Close()
			t.Fatal(err)
		}
		snapshot.Objects = append(snapshot.Objects, fmt.Sprintf("%s|%s|%s|%s", typ, name, table, statement))
	}
	if err := objects.Close(); err != nil {
		t.Fatal(err)
	}
	columns, err := db.Query(`PRAGMA table_info(provider)`)
	if err != nil {
		t.Fatal(err)
	}
	for columns.Next() {
		var cid, notNull, pk int
		var name, typ string
		var defaultValue any
		if err := columns.Scan(&cid, &name, &typ, &notNull, &defaultValue, &pk); err != nil {
			columns.Close()
			t.Fatal(err)
		}
		snapshot.Columns = append(snapshot.Columns, fmt.Sprintf("%d|%s|%s|%d|%v|%d", cid, name, typ, notNull, defaultValue, pk))
	}
	if err := columns.Close(); err != nil {
		t.Fatal(err)
	}
	providers, err := db.Query(`SELECT id,name,channel_key,models FROM provider ORDER BY id`)
	if err != nil {
		t.Fatal(err)
	}
	for providers.Next() {
		var id int64
		var name, channelKey, models string
		if err := providers.Scan(&id, &name, &channelKey, &models); err != nil {
			providers.Close()
			t.Fatal(err)
		}
		snapshot.Providers = append(snapshot.Providers, fmt.Sprintf("%d|%s|%s|%s", id, name, channelKey, models))
	}
	if err := providers.Close(); err != nil {
		t.Fatal(err)
	}
	return snapshot
}

func TestLegacyProviderNameMigrationIsAtomic(t *testing.T) {
	TestLegacyNameNormalizationConflictRollsBack(t)
}

func TestProviderEditKeepsSelectedDisabledModelDisabled(t *testing.T) {
	TestProviderUpdatePreservesDisabledModel(t)
}
