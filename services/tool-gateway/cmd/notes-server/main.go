// notes-server is an MCP server that reads, creates and deletes notes in one folder.
package main

import (
	"context"
	"crypto/rand"
	"errors"
	"flag"
	"fmt"
	"io/fs"
	"log"
	"os"
	"strings"

	"github.com/modelcontextprotocol/go-sdk/mcp"
)

type noteName struct {
	Name string `json:"name" jsonschema:"File name of the note, for example groceries.md"`
}

type newNote struct {
	Name string `json:"name" jsonschema:"File name of the new note, for example groceries.md"`
	Text string `json:"text" jsonschema:"The full text of the note"`
}

// notes works inside one folder. The system refuses any path that leaves it, also through links.
type notes struct{ folder *os.Root }

func (n notes) read(name string) (string, error) {
	if err := n.find(name); err != nil {
		return "", err
	}
	content, err := n.folder.ReadFile(name)
	return string(content), err
}

// create never replaces a note, and a crash cannot leave half of one.
func (n notes) create(name, text string) (string, error) {
	if err := checkName(name); err != nil {
		return "", err
	}
	draft := "." + rand.Text() + ".tmp"
	defer func() { _ = n.folder.Remove(draft) }()
	file, err := n.folder.OpenFile(draft, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
	if err != nil {
		return "", err
	}
	_, err = file.WriteString(text)
	if err := errors.Join(err, file.Sync(), file.Close()); err != nil {
		return "", err
	}
	if err := n.folder.Link(draft, name); errors.Is(err, fs.ErrExist) {
		return "", fmt.Errorf("there is already a note named %q. It was not changed", name)
	} else if err != nil {
		return "", err
	}
	return fmt.Sprintf("Created %s.", name), nil
}

func (n notes) delete(name string) (string, error) {
	if err := n.find(name); err != nil {
		return "", err
	}
	if err := n.folder.Remove(name); err != nil {
		return "", err
	}
	return fmt.Sprintf("Deleted %s.", name), nil
}

func (n notes) find(name string) error {
	if err := checkName(name); err != nil {
		return err
	}
	if info, err := n.folder.Lstat(name); err == nil && info.Mode().IsRegular() {
		return nil
	}
	files, err := fs.ReadDir(n.folder.FS(), ".")
	if err != nil {
		return err
	}
	var names []string
	for _, file := range files {
		if file.Type().IsRegular() && checkName(file.Name()) == nil {
			names = append(names, file.Name())
		}
	}
	existing := strings.Join(names, ", ")
	if existing == "" {
		existing = "none"
	}
	return fmt.Errorf("there is no note named %q. Existing notes: %s", name, existing)
}

func checkName(name string) error {
	switch {
	case name == "":
		return errors.New("the name of the note is missing")
	case strings.ContainsAny(name, `/\`):
		return errors.New("notes can only be used in the notes folder, so a name cannot have a slash")
	case strings.HasPrefix(name, "."):
		return errors.New("the name of a note cannot start with a dot")
	}
	return nil
}

func newServer(folder *os.Root) *mcp.Server {
	n := notes{folder}
	yes, no := true, false
	server := mcp.NewServer(&mcp.Implementation{Name: "notes-server", Version: "0.1.0"}, nil)
	mcp.AddTool(server, &mcp.Tool{
		Name:        "read_note",
		Description: "Read the full text of one note.",
		Annotations: &mcp.ToolAnnotations{ReadOnlyHint: true, OpenWorldHint: &no},
	}, func(_ context.Context, _ *mcp.CallToolRequest, in noteName) (*mcp.CallToolResult, any, error) {
		return result(n.read(in.Name))
	})
	mcp.AddTool(server, &mcp.Tool{
		Name:        "create_note",
		Description: "Create a new note. It cannot change a note that exists.",
		Annotations: &mcp.ToolAnnotations{DestructiveHint: &no, OpenWorldHint: &no},
	}, func(_ context.Context, _ *mcp.CallToolRequest, in newNote) (*mcp.CallToolResult, any, error) {
		return result(n.create(in.Name, in.Text))
	})
	mcp.AddTool(server, &mcp.Tool{
		Name:        "delete_note",
		Description: "Delete one note forever.",
		Annotations: &mcp.ToolAnnotations{DestructiveHint: &yes, OpenWorldHint: &no},
	}, func(_ context.Context, _ *mcp.CallToolRequest, in noteName) (*mcp.CallToolResult, any, error) {
		return result(n.delete(in.Name))
	})
	return server
}

func result(text string, err error) (*mcp.CallToolResult, any, error) {
	if err != nil {
		return nil, nil, err
	}
	return &mcp.CallToolResult{Content: []mcp.Content{&mcp.TextContent{Text: text}}}, nil, nil
}

func main() {
	path := flag.String("folder", "notes", "the folder with the notes; it is created if needed")
	flag.Parse()
	if err := os.MkdirAll(*path, 0o700); err != nil {
		log.Fatal(err)
	}
	folder, err := os.OpenRoot(*path)
	if err != nil {
		log.Fatal(err)
	}
	if err := newServer(folder).Run(context.Background(), &mcp.StdioTransport{}); err != nil {
		log.Fatal(err)
	}
}
