package settings

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func load(t *testing.T, content string) (*Settings, error) {
	t.Helper()
	folder := t.TempDir()
	path := filepath.Join(folder, "settings.yaml")
	catalog := "time: {description: x, program: time-server, trusted: true}\nmail: {description: x, repository: https://example.com/mail}"
	if err := os.WriteFile(filepath.Join(folder, "catalog.yaml"), []byte(catalog), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
	return Load(path)
}

func TestDefaults(t *testing.T) {
	s, err := load(t, "servers: {time: {}, mail: {url: https://example.com/mcp}}\nagents: {jarvis: {time_get_time: allow}}")
	if err != nil {
		t.Fatal(err)
	}
	if s.Listen != "127.0.0.1:8700" || s.State != filepath.Join(s.Folder, "state") {
		t.Errorf("got listen %q and state %q", s.Listen, s.State)
	}
	if len(s.Users) != 1 || s.Users[0] != "owner" {
		t.Errorf("got users %v", s.Users)
	}
	if !s.Servers["time"].IsTrusted() || s.Servers["mail"].IsTrusted() {
		t.Error("only the time server is trusted")
	}
	if got := s.Servers["time"].Timeout(); got != time.Minute {
		t.Errorf("got a time limit of %s", got)
	}
}

func TestMistakes(t *testing.T) {
	for content, want := range map[string]string{
		"":                                "cannot understand",
		"agnets: {}":                      "agnets",
		"listen: 0.0.0.0:8700":            "other computers",
		"listen: ':8700'":                 "other computers",
		"listen: '8700'":                  "missing port",
		"servers: {weather: {}}":          "not in the catalog",
		"servers: {time: {command: [x]}}": "command",
		"servers: {time: {url: 'https://example.com'}}":                             "no url",
		"servers: {mail: {}}":                                                       "needs a url",
		"servers: {mail: {url: 'http://example.com'}}":                              "needs https",
		"servers: {mail: {url: 'ftp://example.com'}}":                               "needs https",
		"servers: {mail: {url: 'https://example.com', arguments: [x]}}":             "no arguments",
		"servers: {time: {timeout_seconds: -1}}":                                    "negative",
		"servers: {time: {}}\nagents: {jarvis: {time_get: yes}}":                    "not allow, ask or block",
		"servers: {time: {}}\nagents: {jarvis: {tiem_get: allow}}":                  "no server named",
		"servers: {time: {}}\nagents: {jarvis: {time_get: block, time_get: allow}}": "already defined",
		"agents: {owner: {}}":                                                       "belongs to a user",
		"users: [sam]\nagents: {sam: {}}":                                           "belongs to a user",
		"users: [Sam]":                                                              "small letters",
		"users: [sam, sam]":                                                         "there twice",
		"agents: {Jarvis: {}}":                                                      "small letters",
	} {
		if _, err := load(t, content); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%q: got %v, want %q", content, err, want)
		}
	}
}

func TestMistakesInTheCatalog(t *testing.T) {
	for entry, want := range map[string]string{
		"{program: x}":                                       "needs a description",
		"{description: x}":                                   "either a program or a repository",
		"{description: x, program: ../x}":                    "not a path",
		"{description: x, program: 'sh -c x'}":               "not a path",
		"{description: x, repository: 'http://example.com'}": "https://",
		"{description: x, program: x, url: 'https://x'}":     "url",
	} {
		folder := t.TempDir()
		for name, content := range map[string]string{"settings.yaml": "servers: {}", "catalog.yaml": "x: " + entry} {
			if err := os.WriteFile(filepath.Join(folder, name), []byte(content), 0o600); err != nil {
				t.Fatal(err)
			}
		}
		if _, err := Load(filepath.Join(folder, "settings.yaml")); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: got %v, want %q", entry, err, want)
		}
	}
}

func TestExampleIsValid(t *testing.T) {
	if _, err := Load("../../example.yaml"); err != nil {
		t.Error(err)
	}
}
