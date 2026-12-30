package main

import (
	"bytes"
	"context"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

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
	for _, wrong := range [][]string{{}, {"nothing"}, {"accept"}, {"show"}, {"key"}, {"key", "stranger"}, {"show", "test_x"}, {"tools", "x"}, {"call", "stranger"}, {"answer", "x", "y"},
		{"-user", "stranger", "auto"}, {"auto", "x"}, {"auto", "on", "soon"}, {"auto", "on", "-1h"}, {"auto", "on", "1h", "x"},
		{"always", "x"}, {"forget", "jarvis"}} {
		if _, err := command(t, folder, "", wrong...); err == nil {
			t.Errorf("%v worked", wrong)
		}
	}
}

func TestPreferences(t *testing.T) {
	port, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	address := port.Addr().String()
	if err := port.Close(); err != nil {
		t.Fatal(err)
	}
	folder := t.TempDir()
	for name, content := range map[string]string{
		"settings.yaml": fmt.Sprintf("listen: %q\nusers: [sam, guest]\nservers: {}\nagents: {jarvis: {}}", address),
		"catalog.yaml":  "test: {description: For tests, program: x}",
	} {
		if err := os.WriteFile(filepath.Join(folder, name), []byte(content), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	ctx, stop := context.WithCancel(t.Context())
	ended := make(chan error, 1)
	go func() {
		ended <- run(ctx, []string{"-settings", filepath.Join(folder, "settings.yaml"), "serve"}, strings.NewReader(""), &bytes.Buffer{})
	}()
	t.Cleanup(func() { stop(); <-ended })
	for deadline := time.Now().Add(10 * time.Second); ; time.Sleep(10 * time.Millisecond) {
		if _, err := command(t, folder, "", "auto"); err == nil {
			break
		} else if time.Now().After(deadline) {
			t.Fatal(err)
		}
	}
	files, err := state.Open(filepath.Join(folder, "state"))
	if err != nil {
		t.Fatal(err)
	}
	if err := files.AlwaysApprove("sam", state.Always{Agent: "jarvis", Tool: "test_echo", Fingerprint: "old"}); err != nil {
		t.Fatal(err)
	}
	for _, step := range []struct{ arguments, want string }{
		{"auto", "Auto mode is off for sam"},
		{"auto on", "AUTO MODE is on for sam: "},
		{"-user guest auto", "Auto mode is off for guest"},
		{"auto on 1h", "AUTO MODE is on for sam until "},
		{"auto off", "Auto mode is off for sam"},
		{"always", "jarvis test_echo, since "},
		{"always", "the tool changed"},
		{"-user guest always", "no tools"},
		{"forget jarvis test_echo", "asks you again"},
		{"always", "no tools"},
	} {
		if got, err := command(t, folder, "", strings.Fields(step.arguments)...); err != nil || !strings.Contains(got, step.want) {
			t.Errorf("%s: got %q (%v), want %q", step.arguments, got, err, step.want)
		}
	}
	if _, err := command(t, folder, "", "forget", "jarvis", "test_echo"); err == nil {
		t.Error("it was forgotten twice")
	}
}
