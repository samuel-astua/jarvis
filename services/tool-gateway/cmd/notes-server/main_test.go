package main

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/modelcontextprotocol/go-sdk/mcp"
)

func TestNotes(t *testing.T) {
	ctx, parent := context.Background(), t.TempDir()
	path := filepath.Join(parent, "notes")
	if err := os.Mkdir(path, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(parent, "secret.md"), []byte("TOP SECRET"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Join(parent, "secret.md"), filepath.Join(path, "link.md")); err != nil {
		t.Fatal(err)
	}
	folder, err := os.OpenRoot(path)
	if err != nil {
		t.Fatal(err)
	}
	ours, theirs := mcp.NewInMemoryTransports()
	if _, err := newServer(folder).Connect(ctx, theirs, nil); err != nil {
		t.Fatal(err)
	}
	session, err := mcp.NewClient(&mcp.Implementation{Name: "test", Version: "1"}, nil).Connect(ctx, ours, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = session.Close() }()

	for _, step := range []struct {
		tool, name, text, want string
		fails                  bool
	}{
		{"read_note", "a.md", "", "Existing notes: none", true},
		{"create_note", "a.md", "Milk y jalapeños\n", "Created a.md.", false},
		{"create_note", "a.md", "other", "already a note", true},
		{"read_note", "a.md", "", "Milk y jalapeños\n", false},
		{"read_note", "b.md", "", `no note named "b.md". Existing notes: a.md`, true},
		{"read_note", "link.md", "", "no note named", true},
		{"create_note", "link.md", "x", "already a note", true},
		{"delete_note", "../secret.md", "", "slash", true},
		{"read_note", "/etc/passwd", "", "slash", true},
		{"create_note", "../b.md", "x", "slash", true},
		{"create_note", "..", "x", "dot", true},
		{"create_note", "", "x", "missing", true},
		{"delete_note", "a.md", "", "Deleted a.md.", false},
		{"delete_note", "a.md", "", "no note named", true},
	} {
		arguments := map[string]any{"name": step.name}
		if step.tool == "create_note" {
			arguments["text"] = step.text
		}
		got, err := session.CallTool(ctx, &mcp.CallToolParams{Name: step.tool, Arguments: arguments})
		if err != nil {
			t.Fatal(err)
		}
		if text := got.Content[0].(*mcp.TextContent).Text; got.IsError != step.fails || !strings.Contains(text, step.want) {
			t.Errorf("%s %q: got %q (failed: %t)", step.tool, step.name, text, got.IsError)
		}
	}
	if secret, _ := os.ReadFile(filepath.Join(parent, "secret.md")); string(secret) != "TOP SECRET" {
		t.Error("a file outside the folder changed")
	}
	if files, _ := os.ReadDir(path); len(files) != 1 {
		t.Errorf("files are left behind: %v", files)
	}
}
