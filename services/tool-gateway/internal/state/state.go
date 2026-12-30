// Package state keeps what the gateway must remember, as files that only their owner can read.
package state

import (
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"syscall"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"
)

// Tool is a tool as its server describes it.
type Tool struct {
	Server      string    `json:"server"`
	Definition  *mcp.Tool `json:"definition"`
	Fingerprint string    `json:"fingerprint"`
}

// NewTool records a tool. The fingerprint covers everything that an agent or the owner sees.
func NewTool(server string, definition *mcp.Tool) (Tool, error) {
	seen := *definition
	seen.Meta, seen.Icons = nil, nil
	content, err := json.Marshal(seen)
	if err != nil {
		return Tool{}, err
	}
	sum := sha256.Sum256(content)
	return Tool{Server: server, Definition: &seen, Fingerprint: hex.EncodeToString(sum[:])}, nil
}

// Tools are stored under the name that agents use, such as notes_read_note.
type Tools map[string]Tool

// Folder is where the files are.
type Folder struct{ path string }

const (
	foundFile     = "found.json"     // The tools that the servers offer. Written by the gateway.
	acceptedFile  = "accepted.json"  // The tools that the owner accepted. Written by commands.
	keysFile      = "keys.json"      // The hash of each agent's key. Written by commands.
	untrustedFile = "untrusted.json" // The chats that read untrusted text. Written by the gateway.
	logFile       = "calls.jsonl"
	keysFolder    = "keys"
)

// Open prepares the folder.
func Open(path string) (*Folder, error) {
	if err := os.MkdirAll(path, 0o700); err != nil {
		return nil, fmt.Errorf("cannot use the state folder: %w", err)
	}
	return &Folder{path}, nil
}

// LockGateway makes sure that only one gateway uses the folder. The system releases the lock when
// the program ends, even after a crash.
func (f *Folder) LockGateway() (release func(), err error) {
	release, err = f.lock("gateway.lock", syscall.LOCK_EX|syscall.LOCK_NB)
	if errors.Is(err, syscall.EWOULDBLOCK) {
		return nil, fmt.Errorf("another gateway already uses %s", f.path)
	}
	return release, err
}

// Found returns the tools that the servers offered the last time they were asked.
func (f *Folder) Found() (Tools, error) { return read[Tools](f, foundFile) }

// Accepted returns the tools as they were when the owner accepted them.
func (f *Folder) Accepted() (Tools, error) { return read[Tools](f, acceptedFile) }

// SaveFound replaces the tools of one server.
func (f *Folder) SaveFound(server string, tools Tools) error {
	return change(f, foundFile, func(found Tools) error {
		for name, tool := range found {
			if tool.Server == server {
				delete(found, name)
			}
		}
		for name, tool := range tools {
			found[name] = tool
		}
		return nil
	})
}

// Accept lets a tool be used, exactly as given. If its server changes it, it is blocked again.
func (f *Folder) Accept(name string, tool Tool) error {
	return change(f, acceptedFile, func(accepted Tools) error {
		accepted[name] = tool
		return nil
	})
}

// NewKey makes a new key for an agent or a user and saves it in a file. An older one stops working.
func (f *Folder) NewKey(name string) (path string, err error) {
	path = f.KeyPath(name)
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return "", err
	}
	key := rand.Text() + rand.Text()
	return path, change(f, keysFile, func(keys map[string]string) error {
		keys[name] = hashKey(key)
		return f.replace(filepath.Join(keysFolder, name+".key"), []byte(key+"\n"))
	})
}

// KeyPath returns where the key of an agent or a user is.
func (f *Folder) KeyPath(name string) string { return f.file(filepath.Join(keysFolder, name+".key")) }

// HasKey says whether an agent or a user has a key.
func (f *Folder) HasKey(name string) (bool, error) {
	keys, err := read[map[string]string](f, keysFile)
	return keys[name] != "", err
}

// KeyName returns whose key it is: the name of an agent or a user.
func (f *Folder) KeyName(key string) (string, bool) {
	keys, err := read[map[string]string](f, keysFile)
	if err != nil {
		return "", false
	}
	hash := []byte(hashKey(key))
	for agent, known := range keys {
		if subtle.ConstantTimeCompare(hash, []byte(known)) == 1 {
			return agent, true
		}
	}
	return "", false
}

// The keys are long and random, so a fast hash is safe here.
func hashKey(key string) string {
	sum := sha256.Sum256([]byte(key))
	return hex.EncodeToString(sum[:])
}

// MarkUntrusted remembers that a chat may have read text that somebody else wrote.
func (f *Folder) MarkUntrusted(agent, chat string) error {
	if marked, err := f.IsUntrusted(agent, chat); err != nil || marked {
		return err
	}
	return change(f, untrustedFile, func(chats map[string]time.Time) error {
		chats[agent+"/"+chat] = time.Now().UTC()
		return nil
	})
}

// IsUntrusted says whether MarkUntrusted was used for a chat.
func (f *Folder) IsUntrusted(agent, chat string) (bool, error) {
	chats, err := read[map[string]time.Time](f, untrustedFile)
	_, marked := chats[agent+"/"+chat]
	return marked, err
}

// Entry is one line of the log.
type Entry struct {
	Time         time.Time       `json:"time"`
	Call         string          `json:"call,omitempty"` // The same for all the lines about one call.
	User         string          `json:"user,omitempty"`
	Agent        string          `json:"agent,omitempty"`
	Chat         string          `json:"chat,omitempty"`
	Tool         string          `json:"tool,omitempty"`
	Event        string          `json:"event"` // decision, answer, result or preference
	Arguments    json.RawMessage `json:"arguments,omitempty"`
	Decision     string          `json:"decision,omitempty"` // allow, ask or block
	Answer       string          `json:"answer,omitempty"`   // What the owner said.
	Via          string          `json:"via,omitempty"`      // Where the owner said it.
	Failed       *bool           `json:"failed,omitempty"`
	Detail       string          `json:"detail,omitempty"`
	Milliseconds int64           `json:"milliseconds,omitempty"`
}

// Log adds a line to the log. It returns once the line is safely stored.
func (f *Folder) Log(entry Entry) error {
	line, err := json.Marshal(entry)
	if err != nil {
		return err
	}
	file, err := os.OpenFile(f.file(logFile), os.O_WRONLY|os.O_APPEND|os.O_CREATE, 0o600)
	if err != nil {
		return err
	}
	_, err = file.Write(append(line, '\n'))
	return errors.Join(err, file.Sync(), file.Close())
}

func (f *Folder) file(name string) string { return filepath.Join(f.path, name) }

func (f *Folder) lock(name string, how int) (release func(), err error) {
	file, err := os.OpenFile(f.file(name), os.O_RDWR|os.O_CREATE, 0o600)
	if err != nil {
		return nil, err
	}
	if err := syscall.Flock(int(file.Fd()), how); err != nil {
		return nil, errors.Join(err, file.Close())
	}
	return func() { _ = file.Close() }, nil
}

func read[M ~map[K]V, K comparable, V any](f *Folder, name string) (M, error) {
	values := M{}
	content, err := os.ReadFile(f.file(name))
	if errors.Is(err, fs.ErrNotExist) {
		return values, nil
	}
	if err != nil {
		return nil, err
	}
	if err := json.Unmarshal(content, &values); err != nil {
		return nil, fmt.Errorf("%s is damaged: %w", f.file(name), err)
	}
	return values, nil
}

// change edits a file. It is replaced in one step, so a crash cannot leave half of it, and a lock
// keeps two programs from losing each other's changes.
func change[M ~map[K]V, K comparable, V any](f *Folder, name string, edit func(M) error) error {
	release, err := f.lock(name+".lock", syscall.LOCK_EX)
	if err != nil {
		return err
	}
	defer release()
	values, err := read[M](f, name)
	if err != nil {
		return err
	}
	if err := edit(values); err != nil {
		return err
	}
	content, err := json.MarshalIndent(values, "", "  ")
	if err != nil {
		return err
	}
	return f.replace(name, content)
}

// replace writes a file in one step.
func (f *Folder) replace(name string, content []byte) error {
	file, err := os.CreateTemp(f.path, filepath.Base(name)+".*.tmp") // Only the owner can read it.
	if err != nil {
		return err
	}
	defer func() { _ = os.Remove(file.Name()) }()
	_, err = file.Write(content)
	if err := errors.Join(err, file.Sync(), file.Close()); err != nil {
		return err
	}
	return os.Rename(file.Name(), f.file(name))
}
