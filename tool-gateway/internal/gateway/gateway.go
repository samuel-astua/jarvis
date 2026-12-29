// Package gateway stands between agents and tools. Agents connect to it as if it were one MCP
// server. It decides about every call, records it and passes it on to the server that has the tool.
package gateway

import (
	"context"
	"crypto/rand"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/samuel-astua/jarvis/tool-gateway/internal/settings"
	"github.com/samuel-astua/jarvis/tool-gateway/internal/state"
)

// Gateway connects agents to tools.
type Gateway struct {
	settingsPath string
	state        *state.Folder
	servers      map[string]*server
	log          *slog.Logger
}

// New prepares a gateway. The rules are read again for every request, so a change to them works at
// once. A change to the servers needs a restart.
func New(settingsPath string, folder *state.Folder, log *slog.Logger) (*Gateway, error) {
	current, err := settings.Load(settingsPath)
	if err != nil {
		return nil, err
	}
	g := &Gateway{settingsPath: settingsPath, state: folder, servers: map[string]*server{}, log: log}
	for name, own := range current.Servers {
		g.servers[name] = &server{name: name, settings: own, folder: current.Folder, state: folder, log: log}
	}
	return g, nil
}

// Run keeps all the servers connected until the context ends.
func (g *Gateway) Run(ctx context.Context) {
	var running sync.WaitGroup
	for _, server := range g.servers {
		running.Go(func() { server.run(ctx) })
	}
	running.Wait()
}

// Decide says whether an agent may use a tool, and why not. The tool must be the one its server
// offers right now, and exactly the one that the owner accepted.
func Decide(rules settings.Rules, accepted state.Tools, name string, tool state.Tool) (reason string, allowed bool) {
	known, ok := accepted[name]
	switch {
	case !ok:
		return "the owner has not accepted this tool yet", false
	case known.Fingerprint != tool.Fingerprint:
		return "this tool changed after the owner accepted it", false
	}
	switch rules[name] {
	case settings.Allow:
		return "allowed by a rule", true
	case settings.Ask:
		return "this tool needs approval, which is not available yet", false
	case settings.Block:
		return "blocked by a rule", false
	default:
		return "there is no rule for this tool and this agent", false
	}
}

type agentKey struct{}

// Handler answers agents over HTTP. Every request needs the key of an agent.
func (g *Gateway) Handler() http.Handler {
	agents := mcp.NewStreamableHTTPHandler(
		func(r *http.Request) *mcp.Server { return g.serverFor(r.Context().Value(agentKey{}).(string)) },
		// Each request stands alone, so one agent can never use the connection of another.
		&mcp.StreamableHTTPOptions{Stateless: true, JSONResponse: true, Logger: g.log},
	)
	withKey := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		key, ok := strings.CutPrefix(r.Header.Get("Authorization"), "Bearer ")
		agent, known := g.state.Agent(key)
		if !ok || !known {
			http.Error(w, "a valid agent key is needed", http.StatusUnauthorized)
			return
		}
		agents.ServeHTTP(w, r.WithContext(context.WithValue(r.Context(), agentKey{}, agent)))
	})
	mux := http.NewServeMux()
	mux.Handle("/mcp", withKey)
	return http.NewCrossOriginProtection().Handler(mux)
}

// serverFor returns the MCP server as one agent sees it.
func (g *Gateway) serverFor(agent string) *mcp.Server {
	server := mcp.NewServer(
		&mcp.Implementation{Name: "tool-gateway", Version: "0.1.0"},
		&mcp.ServerOptions{Capabilities: &mcp.ServerCapabilities{Tools: &mcp.ToolCapabilities{}}},
	)
	server.AddReceivingMiddleware(func(next mcp.MethodHandler) mcp.MethodHandler {
		return func(ctx context.Context, method string, request mcp.Request) (mcp.Result, error) {
			switch request := request.(type) {
			case *mcp.ListToolsRequest:
				return g.listTools(ctx, agent)
			case *mcp.CallToolRequest:
				if request.Params == nil {
					return nil, errors.New("the name of a tool is missing")
				}
				return g.callTool(ctx, agent, request.Params), nil
			default:
				return next(ctx, method, request)
			}
		}
	})
	return server
}

// listTools returns only the tools that the agent may use.
func (g *Gateway) listTools(ctx context.Context, agent string) (*mcp.ListToolsResult, error) {
	rules, accepted, err := g.rules(agent)
	if err != nil {
		return nil, err
	}
	var mu sync.Mutex
	var asking sync.WaitGroup
	result := &mcp.ListToolsResult{Tools: []*mcp.Tool{}}
	for _, server := range g.servers {
		asking.Go(func() {
			tools, err := server.tools(ctx)
			if err != nil {
				g.log.Warn("cannot list tools", "server", server.name, "error", err)
				return
			}
			mu.Lock()
			defer mu.Unlock()
			for name, tool := range tools {
				if _, allowed := Decide(rules, accepted, name, tool); allowed {
					shown := *tool.Definition
					shown.Name = name
					result.Tools = append(result.Tools, &shown)
				}
			}
		})
	}
	asking.Wait()
	slices.SortFunc(result.Tools, func(a, b *mcp.Tool) int { return strings.Compare(a.Name, b.Name) })
	return result, nil
}

// callTool decides about a call, records the decision and only then passes the call on. Problems
// are returned as the result of the tool, so that the model can read them.
func (g *Gateway) callTool(ctx context.Context, agent string, call *mcp.CallToolParamsRaw) *mcp.CallToolResult {
	entry := state.Entry{Call: rand.Text(), Agent: agent, Tool: call.Name}
	server, own, reason, allowed := g.decide(ctx, agent, call.Name)

	decision := entry
	decision.Time, decision.Event = time.Now().UTC(), "decision"
	decision.Arguments, decision.Allowed, decision.Detail = call.Arguments, &allowed, reason
	if err := g.state.Log(decision); err != nil {
		g.log.Error("cannot write the log", "error", err)
		return problem("%s did not run: the gateway cannot write its log.", call.Name)
	}
	if !allowed {
		return problem("%s did not run: %s.", call.Name, reason)
	}

	started := time.Now()
	result, err := server.call(ctx, own, call.Arguments)
	if err != nil {
		result = problem("%s failed: %s.", call.Name, err)
	}

	entry.Time, entry.Event, entry.Failed = time.Now().UTC(), "result", &result.IsError
	entry.Milliseconds = time.Since(started).Milliseconds()
	if err != nil {
		entry.Detail = err.Error()
	}
	if err := g.state.Log(entry); err != nil {
		g.log.Error("cannot write the log", "error", err)
	}
	return result
}

// decide asks the server for its tools on every call, so a tool that changed a moment ago is caught.
func (g *Gateway) decide(ctx context.Context, agent, name string) (s *server, own, reason string, allowed bool) {
	prefix, own, _ := strings.Cut(name, "_")
	s, ok := g.servers[prefix]
	if !ok {
		return nil, "", "there is no such tool", false
	}
	rules, accepted, err := g.rules(agent)
	if err != nil {
		g.log.Error("everything is blocked", "error", err)
		return nil, "", "the gateway cannot read its rules", false
	}
	tools, err := s.tools(ctx)
	if err != nil {
		return nil, "", err.Error(), false
	}
	tool, ok := tools[name]
	if !ok {
		return nil, "", "there is no such tool", false
	}
	reason, allowed = Decide(rules, accepted, name, tool)
	return s, own, reason, allowed
}

func (g *Gateway) rules(agent string) (settings.Rules, state.Tools, error) {
	current, err := settings.Load(g.settingsPath)
	if err != nil {
		return nil, nil, err
	}
	accepted, err := g.state.Accepted()
	return current.Agents[agent], accepted, err
}

func problem(format string, values ...any) *mcp.CallToolResult {
	text := fmt.Sprintf(format, values...)
	return &mcp.CallToolResult{IsError: true, Content: []mcp.Content{&mcp.TextContent{Text: text}}}
}
