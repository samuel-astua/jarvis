// Package gateway stands between agents and tools. Agents connect to it as if it were one MCP
// server. It decides about every call, asks the owner if needed, records it and passes it on to the
// server that has the tool.
package gateway

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/google/jsonschema-go/jsonschema"
	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/samuel-astua/jarvis/services/tool-gateway/internal/requests"
	"github.com/samuel-astua/jarvis/services/tool-gateway/internal/settings"
	"github.com/samuel-astua/jarvis/services/tool-gateway/internal/state"
)

// Extra values in the `_meta` part of MCP messages.
const (
	metaRequestID = "jarvis/request-id" // From the agent: the same if it repeats a call.
	metaChatID    = "jarvis/chat-id"    // From the agent: which chat the call belongs to.
	metaHold      = "jarvis/hold"       // From the agent: it knows that the call waits for the owner.
	metaWaiting   = "jarvis/waiting"    // To the agent: repeat the call to get the result.
)

// An agent that waits repeats its call. The gateway then holds the answer until there is news, but
// not longer than this.
const holdCall = 10 * time.Second

// Gateway connects agents to tools.
type Gateway struct {
	settingsPath string
	state        *state.Folder
	requests     *requests.Book
	servers      map[string]*server
	users        []string
	log          *slog.Logger
	stopping     chan struct{}
}

// New prepares a gateway. The rules are read again for every request, so a change to them works at
// once. A change to the servers or the users needs a restart. `programs` is the folder with the basic
// servers.
func New(settingsPath, programs string, folder *state.Folder, log *slog.Logger) (*Gateway, error) {
	current, err := settings.Load(settingsPath)
	if err != nil {
		return nil, err
	}
	book, err := requests.Open(filepath.Join(current.State, "requests"), time.Now)
	if err != nil {
		return nil, err
	}
	g := &Gateway{
		settingsPath: settingsPath, state: folder, requests: book, servers: map[string]*server{},
		users: current.Users,
		log:   log, stopping: make(chan struct{}),
	}
	for name, own := range current.Servers {
		if own.KeyFile != "" {
			own.KeyFile = current.Path(own.KeyFile)
		}
		g.servers[name] = &server{
			name: name, settings: own, folder: current.Folder, programs: programs, state: folder, log: log,
		}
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

// StopWaiting sends the agents that wait for the owner away. They ask again after a restart.
func (g *Gateway) StopWaiting() { close(g.stopping) }

// Decide says what an agent may do with a tool, and why. The tool must be the one its server offers
// right now, and exactly the one that the owner accepted.
func Decide(rules settings.Rules, accepted state.Tools, name string, tool state.Tool) (settings.Level, string) {
	known, ok := accepted[name]
	switch {
	case !ok:
		return settings.Block, "the owner has not accepted this tool yet"
	case known.Fingerprint != tool.Fingerprint:
		return settings.Block, "this tool changed after the owner accepted it"
	}
	switch rules[name] {
	case settings.Allow:
		return settings.Allow, "allowed by a rule"
	case settings.Ask:
		return settings.Ask, "a rule says to ask"
	case settings.Block:
		return settings.Block, "blocked by a rule"
	default:
		return settings.Block, "there is no rule for this tool and this agent"
	}
}

// onlyReads believes the server, because the owner saw this and accepted it.
func onlyReads(tool state.Tool) bool {
	return tool.Definition.Annotations != nil && tool.Definition.Annotations.ReadOnlyHint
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

// listTools returns only the tools that the agent may use, with or without approval.
func (g *Gateway) listTools(ctx context.Context, agent string) (*mcp.ListToolsResult, error) {
	current, accepted, err := g.rules()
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
				if level, _ := Decide(current.Agents[agent], accepted, name, tool); level != settings.Block {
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

// decision is what the gateway thinks of a call.
type decision struct {
	level   settings.Level
	reason  string
	server  *server // Not set if the call is blocked.
	own     string  // The name that the server uses for the tool.
	tool    state.Tool
	trusted bool
	mustAsk bool   // The level is ask, and nothing that was approved in advance counts.
	advance string // The level is ask, but the user already gave the answer. This says how.
}

func blocked(reason string) decision { return decision{level: settings.Block, reason: reason} }

// decide asks the server for its tools on every call, so a tool that changed a moment ago is caught.
func (g *Gateway) decide(ctx context.Context, agent, chat, name string) decision {
	prefix, own, _ := strings.Cut(name, "_")
	server, ok := g.servers[prefix]
	if !ok {
		return blocked("there is no such tool")
	}
	current, accepted, err := g.rules()
	if err != nil {
		g.log.Error("everything is blocked", "error", err)
		return blocked("the gateway cannot read its rules")
	}
	tools, err := server.tools(ctx)
	if err != nil {
		return blocked(err.Error())
	}
	tool, ok := tools[name]
	if !ok {
		return blocked("there is no such tool")
	}
	d := decision{server: server, own: own, tool: tool, trusted: current.Servers[prefix].IsTrusted()}
	d.level, d.reason = Decide(current.Agents[agent], accepted, name, tool)
	if d.level == settings.Ask || (d.level == settings.Allow && !onlyReads(tool)) {
		// Text that somebody else wrote may have told the model to do this.
		untrusted, err := g.state.IsUntrusted(agent, chat)
		if err != nil {
			g.log.Error("cannot read which chats are untrusted", "error", err)
			return blocked("the gateway cannot read its state")
		}
		if untrusted {
			d.level, d.reason, d.mustAsk = settings.Ask, "this chat read text that somebody else wrote", true
		}
	}
	if d.level == settings.Ask && !d.mustAsk {
		d.advance, _ = g.approvedInAdvance(agent, chat, name, tool.Fingerprint)
	}
	return d
}

func (g *Gateway) rules() (*settings.Settings, state.Tools, error) {
	current, err := settings.Load(g.settingsPath)
	if err != nil {
		return nil, nil, err
	}
	accepted, err := g.state.Accepted()
	return current, accepted, err
}

// callTool answers one call. Problems are returned as the result of the tool, so that the model can
// read them. If the call must wait, the agent gets a sign to repeat it.
func (g *Gateway) callTool(ctx context.Context, agent string, params *mcp.CallToolParamsRaw) *mcp.CallToolResult {
	arguments, err := requests.Normalize(params.Arguments)
	if err != nil {
		return refuse(params.Name, err.Error())
	}
	id, _ := params.Meta[metaRequestID].(string)
	chat, _ := params.Meta[metaChatID].(string)
	hold, _ := params.Meta[metaHold].(bool)
	call := requests.Request{Agent: agent, ID: id, Chat: chat, Tool: params.Name, Arguments: arguments}

	if known, ok := g.requests.Get(agent, id); ok {
		if known.Tool != call.Tool || known.Chat != chat || !bytes.Equal(known.Arguments, arguments) {
			return refuse(call.Tool, "its request ID belongs to another call")
		}
		return g.follow(ctx, known, hold)
	}

	d := g.decide(ctx, agent, chat, call.Tool)
	if d.level != settings.Block {
		if err := checkArguments(d.tool.Definition, arguments); err != nil {
			d = blocked(err.Error())
		} else if id == "" || chat == "" {
			d = blocked("the agent did not send a request ID and a chat ID")
		}
	}
	direct := d.level == settings.Allow && onlyReads(d.tool)
	if d.level == settings.Block || direct {
		call.Approval = rand.Text()[:6]
		if err := g.logDecision(call, d.level, d.reason); err != nil {
			return refuse(call.Tool, "the gateway cannot write its log")
		}
		if direct {
			return g.run(ctx, call, d)
		}
		return refuse(call.Tool, d.reason)
	}

	if call.User, err = g.state.ChatUser(agent, chat); err != nil {
		g.log.Error("cannot read the users of the chats", "error", err)
		return refuse(call.Tool, "the gateway cannot read its state")
	}
	if d.advance != "" {
		d.level, d.reason = settings.Allow, d.advance
	}
	call.Fingerprint, call.Reason, call.MustAsk = d.tool.Fingerprint, d.reason, d.mustAsk
	call.Status = requests.Waiting
	if d.level == settings.Allow {
		call.Status, call.Answered = requests.Approved, time.Now().UTC() // By the rule or in advance.
	}
	saved, added, err := g.requests.Add(call)
	if err != nil {
		g.log.Error("cannot save a request", "error", err)
		return refuse(call.Tool, "the gateway cannot save the request")
	}
	if added {
		if err := g.logDecision(saved, d.level, d.reason); err != nil {
			_ = g.requests.Withdraw(agent, id)
			return refuse(call.Tool, "the gateway cannot write its log")
		}
		if saved.Status == requests.Waiting {
			g.approveWaiting(saved.User) // The user may have changed the preferences a moment ago.
			g.log.Info("approval needed", "agent", agent, "tool", saved.Tool, "answer with", "tool-gateway answer "+saved.Approval)
		}
	}
	return g.follow(ctx, saved, hold)
}

// follow continues a saved request until it has a result or the agent must ask again.
func (g *Gateway) follow(ctx context.Context, r requests.Request, hold bool) *mcp.CallToolResult {
	enough := time.After(holdCall)
	for {
		changed := g.requests.Changed()
		r, _ = g.requests.Get(r.Agent, r.ID)
		switch r.Status {
		case requests.Finished:
			result := &mcp.CallToolResult{}
			if err := json.Unmarshal(r.Result, result); err != nil {
				return refuse(r.Tool, "it already ran, but its saved result is damaged")
			}
			return result
		case requests.Rejected: // The model knows the owner as the user.
			if r.Answer == "no" {
				return refuse(r.Tool, "the user was asked and said no. Do not try again")
			}
			return problem("%s did not run. The user did not approve it and now says: %s", r.Tool, r.Answer)
		case requests.Withdrawn:
			return refuse(r.Tool, "the request was withdrawn")
		case requests.Expired:
			return refuse(r.Tool, "the approval came too late or never came")
		case requests.Interrupted:
			return problem("%s has an unknown outcome: the gateway stopped while it was running. "+
				"It may have done its work. It was not run again.", r.Tool)
		case requests.Approved:
			if result := g.runApproved(ctx, r); result != nil {
				return result
			}
			continue // Another repetition of the same call was faster.
		}
		if hold || r.Status == requests.Running {
			select {
			case <-changed:
				continue
			case <-enough:
			case <-ctx.Done():
			case <-g.stopping:
			}
		}
		result := problem("%s did not run yet: it waits for the owner.", r.Tool)
		if r.Status == requests.Running {
			result = problem("%s is still running.", r.Tool)
		}
		result.Meta = mcp.Meta{metaWaiting: map[string]string{"approval": r.Approval, "status": string(r.Status)}}
		return result
	}
}

// runApproved runs a request, unless something changed since it was approved. It returns nil if the
// request is not approved anymore.
func (g *Gateway) runApproved(ctx context.Context, r requests.Request) *mcp.CallToolResult {
	// From here, the call goes on even if the agent goes away. It gets the result when it asks again.
	ctx = context.WithoutCancel(ctx)
	d := g.decide(ctx, r.Agent, r.Chat, r.Tool)
	if d.level != settings.Block && d.tool.Fingerprint != r.Fingerprint {
		d = blocked("this tool changed after the call was approved")
	}
	if d.level == settings.Block {
		result := refuse(r.Tool, d.reason)
		if err := g.logDecision(r, d.level, d.reason); err != nil {
			g.log.Error("cannot write the log", "error", err)
		}
		if err := g.requests.Finish(r.Agent, r.ID, result); err != nil {
			g.log.Error("cannot save a result", "error", err)
		}
		return result
	}
	started, err := g.requests.Start(r.Agent, r.ID)
	if err != nil {
		g.log.Error("cannot save a request", "error", err)
		return refuse(r.Tool, "the gateway cannot save the request")
	}
	if !started {
		return nil
	}
	var result *mcp.CallToolResult
	if r.Answer != "" && g.logDecision(r, settings.Allow, "approved by the user") != nil {
		result = refuse(r.Tool, "the gateway cannot write its log")
	} else {
		result = g.run(ctx, r, d)
	}
	if err := g.requests.Finish(r.Agent, r.ID, result); err != nil {
		g.log.Error("cannot save a result", "error", err)
	}
	return result
}

// run passes a call on to its server. The decision must already be in the log.
func (g *Gateway) run(ctx context.Context, r requests.Request, d decision) *mcp.CallToolResult {
	if !d.trusted {
		if err := g.state.MarkUntrusted(r.Agent, r.Chat); err != nil {
			g.log.Error("cannot save that a chat is untrusted", "error", err)
			return refuse(r.Tool, "the gateway cannot write its state")
		}
	}
	started := time.Now()
	result, err := d.server.call(ctx, d.own, r.Arguments, r.ID)
	if err != nil {
		result = problem("%s failed: %s.", r.Tool, err)
	}
	entry := newEntry(r, "result")
	entry.Failed, entry.Milliseconds = &result.IsError, time.Since(started).Milliseconds()
	if err != nil {
		entry.Detail = err.Error()
	}
	if err := g.state.Log(entry); err != nil {
		g.log.Error("cannot write the log", "error", err)
	}
	return result
}

// checkArguments finds mistakes before the owner is asked, not after.
func checkArguments(tool *mcp.Tool, arguments json.RawMessage) error {
	content, err := json.Marshal(tool.InputSchema)
	if err != nil {
		return err
	}
	var schema jsonschema.Schema
	if err := json.Unmarshal(content, &schema); err != nil {
		return nil // The server checks its arguments too, and may know kinds of schemas that we do not.
	}
	checks, err := schema.Resolve(nil)
	if err != nil {
		return nil
	}
	var values map[string]any
	if err := json.Unmarshal(arguments, &values); err != nil {
		return err
	}
	if err := checks.Validate(values); err != nil {
		return fmt.Errorf("its arguments are wrong: %s", strings.TrimPrefix(err.Error(), "validating root: "))
	}
	return nil
}

func newEntry(r requests.Request, event string) state.Entry {
	return state.Entry{
		Time: time.Now().UTC(), Call: r.Approval, User: r.User, Agent: r.Agent, Chat: r.Chat, Tool: r.Tool, Event: event,
	}
}

func (g *Gateway) logDecision(r requests.Request, level settings.Level, reason string) error {
	entry := newEntry(r, "decision")
	entry.Arguments, entry.Decision, entry.Detail = r.Arguments, string(level), reason
	err := g.state.Log(entry)
	if err != nil {
		g.log.Error("cannot write the log", "error", err)
	}
	return err
}

func refuse(tool, reason string) *mcp.CallToolResult {
	return problem("%s did not run: %s.", tool, reason)
}

func problem(format string, values ...any) *mcp.CallToolResult {
	text := fmt.Sprintf(format, values...)
	return &mcp.CallToolResult{IsError: true, Content: []mcp.Content{&mcp.TextContent{Text: text}}}
}
