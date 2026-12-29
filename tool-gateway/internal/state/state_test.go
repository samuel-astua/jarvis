package state

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/modelcontextprotocol/go-sdk/mcp"
)

func open(t *testing.T) *Folder {
	t.Helper()
	folder, err := Open(filepath.Join(t.TempDir(), "state"))
	if err != nil {
		t.Fatal(err)
	}
	return folder
}

func tool(t *testing.T, definition mcp.Tool) Tool {
	t.Helper()
	made, err := NewTool("test", &definition)
	if err != nil {
		t.Fatal(err)
	}
	return made
}

func TestFingerprintCoversWhatCanMatter(t *testing.T) {
	base := mcp.Tool{Name: "a", Description: "b", InputSchema: map[string]any{"type": "object", "x": 1}}
	first := tool(t, base)
	if again := tool(t, base); again.Fingerprint != first.Fingerprint {
		t.Error("the same tool has two fingerprints")
	}
	for name, change := range map[string]func(*mcp.Tool){
		"description":  func(d *mcp.Tool) { d.Description = "c" },
		"title":        func(d *mcp.Tool) { d.Title = "c" },
		"input":        func(d *mcp.Tool) { d.InputSchema = map[string]any{"type": "object"} },
		"output":       func(d *mcp.Tool) { d.OutputSchema = map[string]any{"type": "object"} },
		"what it says": func(d *mcp.Tool) { d.Annotations = &mcp.ToolAnnotations{ReadOnlyHint: true} },
	} {
		changed := base
		change(&changed)
		if tool(t, changed).Fingerprint == first.Fingerprint {
			t.Errorf("a change of the %s is not noticed", name)
		}
	}
}

func TestManyChangesAtOnce(t *testing.T) {
	folder := open(t)
	var changes sync.WaitGroup
	for i := range 50 {
		changes.Go(func() {
			if err := folder.Accept(fmt.Sprintf("test_%d", i), Tool{}); err != nil {
				t.Error(err)
			}
		})
	}
	changes.Wait()
	if accepted, err := folder.Accepted(); err != nil || len(accepted) != 50 {
		t.Errorf("%d tools were saved (%v)", len(accepted), err)
	}
}

func TestSaveFoundReplacesOnlyOneServer(t *testing.T) {
	folder := open(t)
	for _, step := range []struct {
		server string
		tools  Tools
	}{
		{"a", Tools{"a_old": {Server: "a"}}}, {"b", Tools{"b_x": {Server: "b"}}}, {"a", Tools{"a_new": {Server: "a"}}},
	} {
		if err := folder.SaveFound(step.server, step.tools); err != nil {
			t.Fatal(err)
		}
	}
	found, err := folder.Found()
	if _, ok := found["a_new"]; err != nil || !ok || len(found) != 2 {
		t.Errorf("got %v (%v)", found, err)
	}
}

func TestOnlyOneGateway(t *testing.T) {
	folder := open(t)
	release, err := folder.LockGateway()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := folder.LockGateway(); err == nil {
		t.Error("a second gateway could start")
	}
	release()
	if release, err = folder.LockGateway(); err != nil {
		t.Errorf("the folder is still locked: %v", err)
	} else {
		release()
	}
}

func TestOnlyTheOwnerCanReadTheFiles(t *testing.T) {
	folder := open(t)
	key, err := folder.NewKey("jarvis")
	if err != nil {
		t.Fatal(err)
	}
	if err := folder.Log(Entry{}); err != nil {
		t.Fatal(err)
	}
	files, err := os.ReadDir(folder.path)
	if err != nil {
		t.Fatal(err)
	}
	for _, file := range files {
		info, err := file.Info()
		if err != nil {
			t.Fatal(err)
		}
		if info.Mode().Perm() != 0o600 {
			t.Errorf("%s has permissions %s", file.Name(), info.Mode())
		}
		if content, _ := os.ReadFile(folder.file(file.Name())); strings.Contains(string(content), key) {
			t.Errorf("%s has the key", file.Name())
		}
	}
	if agent, ok := folder.Agent(key); !ok || agent != "jarvis" {
		t.Errorf("the key belongs to %q", agent)
	}
}
