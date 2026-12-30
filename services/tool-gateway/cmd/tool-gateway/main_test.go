package main

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/samuel-astua/jarvis/services/tool-gateway/internal/state"
)

// command runs one command as the owner would, with an answer to its question.
func command(t *testing.T, folder, answer string, arguments ...string) (string, error) {
	t.Helper()
	var out bytes.Buffer
	arguments = append([]string{"-settings", filepath.Join(folder, "settings.yaml")}, arguments...)
	err := run(context.Background(), arguments, strings.NewReader(answer), &out)
	return out.String(), err
}

func offer(t *testing.T, folder, description string) {
	t.Helper()
	files, err := state.Open(filepath.Join(folder, "state"))
	if err != nil {
		t.Fatal(err)
	}
	tool, err := state.NewTool("test", &mcp.Tool{Name: "echo", Description: description})
	if err != nil {
		t.Fatal(err)
	}
	if err := files.SaveFound("test", state.Tools{"test_echo": tool}); err != nil {
		t.Fatal(err)
	}
}

func TestAccept(t *testing.T) {
	folder := t.TempDir()
	settings := "servers: {test: {}}\nagents: {jarvis: {test_echo: allow, test_gone: ask}}"
	if err := os.WriteFile(filepath.Join(folder, "settings.yaml"), []byte(settings), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(folder, "catalog.yaml"), []byte("test: {description: For tests, program: x}"), 0o600); err != nil {
		t.Fatal(err)
	}
	expect := func(want string, answer string, arguments ...string) {
		t.Helper()
		if got, err := command(t, folder, answer, arguments...); err != nil || !strings.Contains(got, want) {
			t.Errorf("%v: got %q (%v), want %q", arguments, got, err, want)
		}
	}
	offer(t, folder, "first")
	expect("test_echo  new", "", "tools")
	expect("rule for test_gone", "", "tools")
	for _, answer := range []string{"", "\n", "n\n", "yess\n", "ok\n"} {
		expect("was not accepted", answer, "accept", "test_echo")
	}
	expect("test_echo  new", "", "tools")
	expect("is accepted", "y\n", "accept", "test_echo")
	expect("test_echo  accepted", "", "tools")

	offer(t, folder, "second \u202e\x1b[2J") // Characters that could hide text in a terminal.
	expect("test_echo  changed", "", "tools")
	expect(`"first"`, "", "show", "test_echo")
	expect(`second \u202e`, "", "show", "test_echo")

	expect("jarvis.key", "", "key", "jarvis")
	expect("owner.key", "", "key", "owner")
	expect("test    yes  this repository", "", "catalog")
	for _, wrong := range [][]string{{}, {"nothing"}, {"accept"}, {"show"}, {"key"}, {"key", "stranger"}, {"show", "test_x"}, {"tools", "x"}, {"call", "stranger"}, {"answer", "x", "y"}} {
		if _, err := command(t, folder, "", wrong...); err == nil {
			t.Errorf("%v worked", wrong)
		}
	}
}
