package gateway

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"maps"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/samuel-astua/jarvis/services/tool-gateway/internal/settings"
	"github.com/samuel-astua/jarvis/services/tool-gateway/internal/state"
)

const (
	connectTimeout = 30 * time.Second
	listTimeout    = 10 * time.Second
	firstRetry     = 500 * time.Millisecond
	lastRetry      = 30 * time.Second
)

// Model servers accept only these names.
var toolName = regexp.MustCompile(`^[a-zA-Z0-9_-]{1,64}$`)

var errNotConnected = errors.New("its server is not connected")

// server is the gateway's connection to one MCP server.
type server struct {
	name     string
	settings settings.Server
	folder   string // Relative paths start here.
	programs string // Where the basic servers are.
	state    *state.Folder
	log      *slog.Logger

	mu      sync.Mutex
	session *mcp.ClientSession
	saved   state.Tools // What the state folder has, to write only changes.
}

// run keeps the server connected until the context ends.
func (s *server) run(ctx context.Context) {
	wait := firstRetry
	for ctx.Err() == nil {
		started := time.Now()
		session, err := s.connect(ctx)
		if err == nil {
			stop := context.AfterFunc(ctx, s.disconnect) // Otherwise Wait never returns.
			err = session.Wait()
			stop()
		}
		s.disconnect()
		if ctx.Err() != nil {
			return
		}
		s.log.Warn("server disconnected", "server", s.name, "error", err, "after", time.Since(started))
		if time.Since(started) > lastRetry { // It worked for a while, so this is a new problem.
			wait = firstRetry
		}
		select {
		case <-ctx.Done():
		case <-time.After(wait):
		}
		wait = min(wait*2, lastRetry)
	}
}

func (s *server) connect(ctx context.Context) (*mcp.ClientSession, error) {
	client := mcp.NewClient(
		&mcp.Implementation{Name: "tool-gateway", Version: "0.1.0"},
		&mcp.ClientOptions{
			// Servers get no special abilities, such as asking the model or the user something.
			Capabilities: &mcp.ClientCapabilities{},
			ToolListChangedHandler: func(ctx context.Context, _ *mcp.ToolListChangedRequest) {
				go func() { _, _ = s.tools(context.WithoutCancel(ctx)) }()
			},
		},
	)
	connecting, cancel := context.WithTimeout(ctx, connectTimeout)
	defer cancel()
	transport, err := s.transport()
	if err != nil {
		return nil, err
	}
	session, err := client.Connect(connecting, transport, nil)
	if err != nil {
		return nil, err
	}
	s.mu.Lock()
	s.session = session
	s.mu.Unlock()
	tools, err := s.tools(ctx)
	if err != nil {
		return nil, err
	}
	s.log.Info("server connected", "server", s.name, "tools", len(tools))
	return session, nil
}

// transport connects to a basic server by starting it, and to any other server over HTTPS.
func (s *server) transport() (mcp.Transport, error) {
	if s.settings.Entry.Program == "" {
		transport := &mcp.StreamableClientTransport{Endpoint: s.settings.URL}
		if s.settings.KeyFile != "" {
			key, err := os.ReadFile(s.settings.KeyFile)
			if err != nil {
				return nil, err
			}
			// The library does not follow redirects to other hosts, so they cannot get the key.
			transport.HTTPClient = &http.Client{Transport: withKey(strings.TrimSpace(string(key)))}
		}
		return transport, nil
	}
	command := exec.Command(filepath.Join(s.programs, s.settings.Entry.Program), s.settings.Arguments...)
	command.Dir = s.folder
	command.Stderr = os.Stderr
	command.Env = environment(s.settings.Env)
	return &mcp.CommandTransport{Command: command}, nil
}

// withKey adds a key to each request.
type withKey string

func (key withKey) RoundTrip(request *http.Request) (*http.Response, error) {
	request = request.Clone(request.Context())
	request.Header.Set("Authorization", "Bearer "+string(key))
	return http.DefaultTransport.RoundTrip(request)
}

// environment gives a server only the basics and its own values, not the secrets of the gateway.
func environment(own map[string]string) []string {
	var result []string
	for _, name := range []string{"PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "USER"} {
		if value, ok := os.LookupEnv(name); ok {
			result = append(result, name+"="+value)
		}
	}
	for name, value := range own {
		result = append(result, name+"="+value)
	}
	return result
}

func (s *server) current() *mcp.ClientSession {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.session
}

func (s *server) disconnect() {
	s.mu.Lock()
	session := s.session
	s.session = nil
	s.mu.Unlock()
	if session != nil {
		_ = session.Close()
	}
}

// tools asks the server for its tools and remembers them for the owner to see.
func (s *server) tools(ctx context.Context) (state.Tools, error) {
	session := s.current()
	if session == nil {
		return nil, errNotConnected
	}
	asking, cancel := context.WithTimeout(ctx, listTimeout)
	defer cancel()
	tools := state.Tools{}
	for definition, err := range session.Tools(asking, nil) {
		if err != nil {
			if ctx.Err() == nil { // The agent is still there, so the server is the problem.
				_ = session.Close() // This makes `run` connect again.
			}
			return nil, fmt.Errorf("%w: %w", errNotConnected, err)
		}
		name := s.name + "_" + definition.Name
		if !toolName.MatchString(name) {
			s.log.Warn("tool ignored: its name is not valid", "server", s.name, "tool", definition.Name)
			continue
		}
		tool, err := state.NewTool(s.name, definition)
		if err != nil {
			return nil, err
		}
		tools[name] = tool
	}
	return tools, s.save(tools)
}

func (s *server) save(tools state.Tools) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	same := func(a, b state.Tool) bool { return a.Fingerprint == b.Fingerprint }
	if s.saved != nil && maps.EqualFunc(s.saved, tools, same) {
		return nil
	}
	if err := s.state.SaveFound(s.name, tools); err != nil {
		return err
	}
	s.saved = tools
	return nil
}

// call runs a tool. Servers get the ID of the request too, and can use it to recognize a repeated call.
func (s *server) call(ctx context.Context, tool string, arguments json.RawMessage, requestID string) (*mcp.CallToolResult, error) {
	session := s.current()
	if session == nil {
		return nil, errNotConnected
	}
	ctx, cancel := context.WithTimeout(ctx, s.settings.Timeout())
	defer cancel()
	call := &mcp.CallToolParams{Name: tool, Arguments: arguments}
	if requestID != "" {
		call.Meta = mcp.Meta{metaRequestID: requestID}
	}
	result, err := session.CallTool(ctx, call)
	switch {
	case errors.Is(ctx.Err(), context.DeadlineExceeded):
		return nil, fmt.Errorf("it gave no result within %s. It may still finish its work", s.settings.Timeout())
	case err != nil:
		return nil, fmt.Errorf("%w. It may have done its work", err)
	case result.NeedsInput():
		return nil, errors.New("it asked for more input, which the gateway does not support")
	}
	return result, nil
}
