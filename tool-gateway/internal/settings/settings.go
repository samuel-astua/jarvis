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

// Server is an MCP server: either a command to run or the address of a running one.
type Server struct {
	Command        []string          `yaml:"command"`
	Env            map[string]string `yaml:"env"`
	URL            string            `yaml:"url"`
	TimeoutSeconds int               `yaml:"timeout_seconds"`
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
	Servers map[string]Server `yaml:"servers"`
	Agents  map[string]Rules  `yaml:"agents"`

	// Folder is where the file is. Relative paths in the file start there.
	Folder string `yaml:"-"`
}

const defaultTimeoutSeconds = 60

// A server name has no underscore, so in `notes_read_note` the first one ends the server name.
var (
	serverName = regexp.MustCompile(`^[a-z][a-z0-9]*$`)
	agentName  = regexp.MustCompile(`^[a-z][a-z0-9-]*$`)
)

// Load reads and checks a settings file.
func Load(path string) (*Settings, error) {
	content, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("cannot read the settings: %w", err)
	}
	folder, err := filepath.Abs(filepath.Dir(path))
	if err != nil {
		return nil, err
	}
	s := &Settings{Listen: "127.0.0.1:8700", State: "state", Folder: folder}
	decoder := yaml.NewDecoder(bytes.NewReader(content))
	decoder.KnownFields(true) // A typo must not silently remove a rule.
	if err := decoder.Decode(s); err != nil {
		return nil, fmt.Errorf("cannot understand %s: %w", path, err)
	}
	if !filepath.IsAbs(s.State) {
		s.State = filepath.Join(folder, s.State)
	}
	if err := s.check(); err != nil {
		return nil, fmt.Errorf("%s has mistakes:\n%w", path, err)
	}
	return s, nil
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
		if !serverName.MatchString(name) {
			report("servers: the name %q may only have small letters and numbers", name)
		}
		if (len(server.Command) == 0) == (server.URL == "") {
			report("servers.%s: needs either a command or a url", name)
		}
		if server.URL != "" {
			address, err := url.Parse(server.URL)
			if err != nil {
				report("servers.%s: %w", name, err)
			} else if address.Scheme != "https" && (address.Scheme != "http" || !isThisComputer(address.Hostname())) {
				report("servers.%s: another computer needs https", name)
			}
		}
		if server.TimeoutSeconds < 0 {
			report("servers.%s: timeout_seconds cannot be negative", name)
		}
		if server.TimeoutSeconds == 0 {
			server.TimeoutSeconds = defaultTimeoutSeconds
			s.Servers[name] = server
		}
	}
	for agent, rules := range s.Agents {
		if !agentName.MatchString(agent) {
			report("agents: the name %q may only have small letters, numbers and hyphens", agent)
		}
		for tool, level := range rules {
			if level != Allow && level != Ask && level != Block {
				report("agents.%s.%s: %q is not allow, ask or block", agent, tool, level)
			}
			if server, _, _ := strings.Cut(tool, "_"); s.Servers[server].TimeoutSeconds == 0 {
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
