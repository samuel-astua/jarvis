// Package settings reads the file that lists the tool servers and the rules of each agent.
package settings

import (
	"bytes"
	"errors"
	"fmt"
	"net"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"time"

	"go.yaml.in/yaml/v3"
)

// Level says what an agent may do with a tool.
type Level string

const (
	Allow Level = "allow"
	Ask   Level = "ask"
	Block Level = "block"
)

// Entry describes an MCP server in the catalog.
type Entry struct {
	Description string `yaml:"description"`
	Program     string `yaml:"program"`    // For a basic server, which the gateway starts itself.
	Repository  string `yaml:"repository"` // For all others, which run on their own.
	Trusted     bool   `yaml:"trusted"`    // Nobody else can write what its tools return.
}

// Server is an MCP server that is on.
type Server struct {
	// For a basic server.
	Arguments []string          `yaml:"arguments"`
	Env       map[string]string `yaml:"env"`
	// For all others.
	URL     string `yaml:"url"`
	KeyFile string `yaml:"key_file"`

	TimeoutSeconds int   `yaml:"timeout_seconds"`
	Trusted        *bool `yaml:"trusted"` // Replaces the value of the catalog.

	Entry Entry `yaml:"-"`
}

// IsTrusted says whether text from this server may be believed.
func (s Server) IsTrusted() bool {
	if s.Trusted != nil {
		return *s.Trusted
	}
	return s.Entry.Trusted
}

// Timeout is the time limit for one call.
func (s Server) Timeout() time.Duration {
	return time.Duration(s.TimeoutSeconds) * time.Second
}

// Rules gives a level to each tool. A tool that is missing is blocked.
type Rules map[string]Level

// Settings is the whole file.
type Settings struct {
	Listen  string            `yaml:"listen"`
	State   string            `yaml:"state"`
	Catalog string            `yaml:"catalog"`
	Servers map[string]Server `yaml:"servers"`
	Users   []string          `yaml:"users"` // The people who answer approvals.
	Agents  map[string]Rules  `yaml:"agents"`

	// Folder is where the file is. Relative paths in the file start there.
	Folder string `yaml:"-"`
	// Known is the whole catalog, with the servers that are off too.
	Known map[string]Entry `yaml:"-"`
}

// DefaultUser is the only user if the settings have none.
const DefaultUser = "owner"

const defaultTimeoutSeconds = 60

// A server name has no underscore, so in `notes_read_note` the first one ends the server name.
var (
	serverName  = regexp.MustCompile(`^[a-z][a-z0-9]*$`)
	agentName   = regexp.MustCompile(`^[a-z][a-z0-9-]*$`)
	programName = regexp.MustCompile(`^[a-z][a-z0-9.-]*$`) // Never a path.
)

// Load reads and checks a settings file and its catalog.
func Load(path string) (*Settings, error) {
	folder, err := filepath.Abs(filepath.Dir(path))
	if err != nil {
		return nil, err
	}
	s := &Settings{Listen: "127.0.0.1:8700", State: "state", Catalog: "catalog.yaml", Folder: folder}
	if err := decode(path, s); err != nil {
		return nil, err
	}
	s.State, s.Catalog = s.Path(s.State), s.Path(s.Catalog)
	if err := decode(s.Catalog, &s.Known); err != nil {
		return nil, err
	}
	if len(s.Users) == 0 {
		s.Users = []string{DefaultUser}
	}
	if err := checkCatalog(s.Known); err != nil {
		return nil, fmt.Errorf("%s has mistakes:\n%w", s.Catalog, err)
	}
	if err := s.check(); err != nil {
		return nil, fmt.Errorf("%s has mistakes:\n%w", path, err)
	}
	return s, nil
}

// Path returns a path of the settings as a full path.
func (s *Settings) Path(path string) string {
	if filepath.IsAbs(path) {
		return path
	}
	return filepath.Join(s.Folder, path)
}

func decode(path string, into any) error {
	content, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf("cannot read the settings: %w", err)
	}
	decoder := yaml.NewDecoder(bytes.NewReader(content))
	decoder.KnownFields(true) // A typo must not silently remove a rule.
	if err := decoder.Decode(into); err != nil {
		return fmt.Errorf("cannot understand %s: %w", path, err)
	}
	return nil
}

func checkCatalog(catalog map[string]Entry) error {
	var problems []error
	for name, entry := range catalog {
		report := func(text string) { problems = append(problems, fmt.Errorf("%s: %s", name, text)) }
		if !serverName.MatchString(name) {
			report("a name may only have small letters and numbers")
		}
		if entry.Description == "" {
			report("needs a description")
		}
		if (entry.Program == "") == (entry.Repository == "") {
			report("needs either a program or a repository")
		}
		if entry.Program != "" && !programName.MatchString(entry.Program) {
			report("program is the name of a program next to the gateway, not a path or a command")
		}
		if entry.Repository != "" && !strings.HasPrefix(entry.Repository, "https://") {
			report("repository must start with https://")
		}
	}
	return errors.Join(problems...)
}

func (s *Settings) check() error {
	var problems []error
	report := func(format string, values ...any) {
		problems = append(problems, fmt.Errorf(format, values...))
	}
	if host, _, err := net.SplitHostPort(s.Listen); err != nil {
		report("listen: %w", err)
	} else if !isThisComputer(host) {
		report("listen: %q can be reached from other computers; use 127.0.0.1", s.Listen)
	}
	for name, server := range s.Servers {
		entry, ok := s.Known[name]
		if !ok {
			report("servers.%s: is not in the catalog. Add it to %s first", name, s.Catalog)
			continue
		}
		server.Entry = entry
		if server.TimeoutSeconds == 0 {
			server.TimeoutSeconds = defaultTimeoutSeconds
		}
		s.Servers[name] = server
		if server.TimeoutSeconds < 0 {
			report("servers.%s: timeout_seconds cannot be negative", name)
		}
		if entry.Program != "" {
			if server.URL != "" || server.KeyFile != "" {
				report("servers.%s: the gateway starts this one itself, so it has no url or key_file", name)
			}
			continue
		}
		if len(server.Arguments) > 0 || len(server.Env) > 0 {
			report("servers.%s: runs on its own, so it has no arguments or env", name)
		}
		address, err := url.Parse(server.URL)
		if err != nil {
			report("servers.%s: %w", name, err)
		} else if address.Host == "" {
			report("servers.%s: needs a url", name)
		} else if address.Scheme != "https" && (address.Scheme != "http" || !isThisComputer(address.Hostname())) {
			report("servers.%s: another computer needs https", name)
		}
	}
	for i, user := range s.Users {
		if !agentName.MatchString(user) {
			report("users: the name %q may only have small letters, numbers and hyphens", user)
		}
		if slices.Contains(s.Users[:i], user) {
			report("users: %q is there twice", user)
		}
	}
	for agent, rules := range s.Agents {
		if !agentName.MatchString(agent) {
			report("agents: the name %q may only have small letters, numbers and hyphens", agent)
		}
		if slices.Contains(s.Users, agent) {
			report("agents: the name %q belongs to a user", agent)
		}
		for tool, level := range rules {
			if level != Allow && level != Ask && level != Block {
				report("agents.%s.%s: %q is not allow, ask or block", agent, tool, level)
			}
			server, _, _ := strings.Cut(tool, "_")
			if _, ok := s.Servers[server]; !ok {
				report("agents.%s.%s: there is no server named %q", agent, tool, server)
			}
		}
	}
	return errors.Join(problems...)
}

func isThisComputer(host string) bool {
	ip := net.ParseIP(host)
	return host == "localhost" || (ip != nil && ip.IsLoopback())
}
