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
	path := filepath.Join(t.TempDir(), "settings.yaml")
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
	return Load(path)
}

func TestDefaults(t *testing.T) {
	s, err := load(t, "servers: {time: {command: [time-server]}}\nagents: {jarvis: {time_get_time: allow}}")
	if err != nil {
		t.Fatal(err)
	}
	if s.Listen != "127.0.0.1:8700" || s.State != filepath.Join(s.Folder, "state") {
		t.Errorf("got listen %q and state %q", s.Listen, s.State)
	}
	if got := s.Servers["time"].Timeout(); got != time.Minute {
		t.Errorf("got a time limit of %s", got)
	}
}

func TestMistakes(t *testing.T) {
	for content, want := range map[string]string{
		"":                                   "cannot understand",
		"agnets: {}":                         "agnets",
		"listen: 0.0.0.0:8700":               "other computers",
		"listen: ':8700'":                    "other computers",
		"listen: '8700'":                     "missing port",
		"servers: {time: {}}":                "either a command or a url",
		"servers: {my_time: {command: [x]}}": "small letters",
		"servers: {time: {command: [x], url: 'http://localhost'}}":                              "either a command or a url",
		"servers: {time: {url: 'http://example.com'}}":                                          "needs https",
		"servers: {time: {url: 'file:///x'}}":                                                   "needs https",
		"servers: {time: {command: [x], timeout_seconds: -1}}":                                  "negative",
		"servers: {time: {command: [x]}}\nagents: {jarvis: {time_get: yes}}":                    "not allow, ask or block",
		"servers: {time: {command: [x]}}\nagents: {jarvis: {tiem_get: allow}}":                  "no server named",
		"servers: {time: {command: [x]}}\nagents: {jarvis: {time_get: block, time_get: allow}}": "already defined",
		"agents: {Jarvis: {}}": "small letters",
	} {
		if _, err := load(t, content); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%q: got %v, want %q", content, err, want)
		}
	}
}

func TestExampleIsValid(t *testing.T) {
	if _, err := Load("../../example.yaml"); err != nil {
		t.Error(err)
	}
}
