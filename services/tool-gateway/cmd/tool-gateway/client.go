package main

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/samuel-astua/jarvis/services/tool-gateway/internal/gateway"
	"github.com/samuel-astua/jarvis/services/tool-gateway/internal/state"
)

// person is a user of the gateway who runs a command.
type person struct {
	name    string
	gateway string
	folder  *state.Folder
}

// client sends requests to the running gateway with the key of an agent or a user.
func client(folder *state.Folder, name string) (*http.Client, error) {
	key, err := os.ReadFile(folder.KeyPath(name))
	if err != nil {
		return nil, fmt.Errorf("there is no key for %s. Make one with: tool-gateway key %s", name, name)
	}
	return &http.Client{Transport: withKey(strings.TrimSpace(string(key)))}, nil
}

type withKey string

func (key withKey) RoundTrip(request *http.Request) (*http.Response, error) {
	request = request.Clone(request.Context())
	request.Header.Set("Authorization", "Bearer "+string(key))
	return http.DefaultTransport.RoundTrip(request)
}

// send talks to the part of the gateway that only users can use.
func (p person) send(ctx context.Context, method, path string, body, into any) error {
	web, err := client(p.folder, p.name)
	if err != nil {
		return err
	}
	content, err := json.Marshal(body)
	if err != nil {
		return err
	}
	request, err := http.NewRequestWithContext(ctx, method, p.gateway+path, bytes.NewReader(content))
	if err != nil {
		return err
	}
	response, err := web.Do(request)
	if err != nil {
		return fmt.Errorf("cannot reach the gateway: %w", err)
	}
	defer func() { _ = response.Body.Close() }()
	if response.StatusCode == http.StatusNoContent {
		return nil
	}
	if response.StatusCode != http.StatusOK {
		text, _ := io.ReadAll(io.LimitReader(response.Body, 1000))
		return errors.New(strings.TrimSpace(string(text)))
	}
	return json.NewDecoder(response.Body).Decode(into)
}

// answer shows calls that wait and sends what the owner says. The gateway decides what it means.
func answer(ctx context.Context, in *bufio.Reader, out io.Writer, me person, ids []string) error {
	var waiting []gateway.Approval
	if len(ids) == 0 {
		if err := me.send(ctx, "GET", "/approvals", nil, &waiting); err != nil {
			return err
		}
		if len(waiting) == 0 {
			fmt.Fprintln(out, "Nothing waits for you")
		}
	}
	for _, id := range ids {
		var approval gateway.Approval
		if err := me.send(ctx, "GET", "/approvals/"+url.PathEscape(id), nil, &approval); err != nil {
			return err
		}
		waiting = append(waiting, approval)
	}
	for _, approval := range waiting {
		fmt.Fprintf(out, "[%s] %s", approval.ID, approval.Text)
		if approval.Status != "waiting" {
			fmt.Fprintf(out, "This request is already %s\n", approval.Status)
			continue
		}
		fmt.Fprint(out, "yes, no, always, or tell the agent what to do (Enter leaves it waiting): ")
		text, err := in.ReadString('\n')
		if err != nil && !errors.Is(err, io.EOF) {
			return err
		}
		if strings.TrimSpace(text) == "" {
			fmt.Fprintln(out)
			continue
		}
		var answered gateway.Approval
		said := gateway.Answer{Answer: text, Via: "terminal"}
		if err := me.send(ctx, "POST", "/approvals/"+url.PathEscape(approval.ID), said, &answered); err != nil {
			fmt.Fprintf(out, "Not saved: %s\n", err)
			continue
		}
		fmt.Fprintf(out, "%s is %s\n", approval.ID, answered.Status)
	}
	return nil
}

// auto shows or changes auto mode.
func auto(ctx context.Context, out io.Writer, me person, values []string) error {
	var now gateway.Preferences
	switch {
	case len(values) == 0:
		if err := me.send(ctx, "GET", "/preferences", nil, &now); err != nil {
			return err
		}
	case len(values) == 1 && values[0] == "off":
		if err := me.send(ctx, "PUT", "/preferences/auto", gateway.Auto{}, &now); err != nil {
			return err
		}
	case len(values) <= 2 && values[0] == "on":
		change := gateway.Auto{On: true}
		if len(values) == 2 {
			limit, err := time.ParseDuration(values[1])
			if err != nil || limit < time.Second {
				return fmt.Errorf("%q is not a time such as 30m or 1h", values[1])
			}
			change.ForSeconds = int64(limit / time.Second)
		}
		if err := me.send(ctx, "PUT", "/preferences/auto", change, &now); err != nil {
			return err
		}
	default:
		return errUsage
	}
	switch {
	case !now.Auto:
		fmt.Fprintf(out, "Auto mode is off for %s\n", me.name)
	case now.AutoUntil.IsZero():
		fmt.Fprintf(out, "AUTO MODE is on for %s: tools run without asking you\n", me.name)
	default:
		fmt.Fprintf(out, "AUTO MODE is on for %s until %s: tools run without asking you\n",
			me.name, now.AutoUntil.Local().Format("2006-01-02 15:04"))
	}
	return nil
}

func listAlways(ctx context.Context, out io.Writer, me person) error {
	var now gateway.Preferences
	if err := me.send(ctx, "GET", "/preferences", nil, &now); err != nil {
		return err
	}
	if len(now.Always) == 0 {
		fmt.Fprintln(out, "There are no tools that you always approve")
	}
	accepted, err := me.folder.Accepted()
	if err != nil {
		return err
	}
	for _, tool := range now.Always {
		note := ""
		if accepted[tool.Tool].Fingerprint != tool.Fingerprint {
			note = " (the tool changed, so you are asked again)"
		}
		fmt.Fprintf(out, "%s %s, since %s%s\n", tool.Agent, tool.Tool, tool.Since.Local().Format("2006-01-02 15:04"), note)
	}
	return nil
}

func forget(ctx context.Context, out io.Writer, me person, agent, tool string) error {
	path := "/preferences/always/" + url.PathEscape(agent) + "/" + url.PathEscape(tool)
	if err := me.send(ctx, "DELETE", path, nil, &gateway.Preferences{}); err != nil {
		return err
	}
	fmt.Fprintf(out, "%s asks you again before it runs %s\n", agent, tool)
	return nil
}

// call acts as an agent. It repeats the call while the gateway says that it must wait.
func call(ctx context.Context, out io.Writer, me person, agent string, values []string) error {
	web, err := client(me.folder, agent)
	if err != nil {
		return err
	}
	session, err := mcp.NewClient(&mcp.Implementation{Name: "tool-gateway-call", Version: "0.1.0"}, nil).Connect(
		ctx, &mcp.StreamableClientTransport{
			Endpoint: me.gateway + "/mcp", HTTPClient: web, DisableStandaloneSSE: true,
		}, nil)
	if err != nil {
		return err
	}
	defer func() { _ = session.Close() }()
	if len(values) == 0 {
		for tool, err := range session.Tools(ctx, nil) {
			if err != nil {
				return err
			}
			fmt.Fprintf(out, "%s: %s\n", tool.Name, gateway.Visible(tool.Description))
		}
		return nil
	}
	chat := "command-" + rand.Text()
	if err := me.send(ctx, "PUT", "/chats/"+url.PathEscape(agent)+"/"+chat, nil, nil); err != nil {
		return err
	}
	params := &mcp.CallToolParams{Name: values[0], Arguments: json.RawMessage("{}"), Meta: mcp.Meta{
		"jarvis/request-id": rand.Text(), "jarvis/chat-id": chat,
	}}
	if len(values) == 2 {
		if !json.Valid([]byte(values[1])) {
			return errors.New("the arguments are not valid JSON")
		}
		params.Arguments = json.RawMessage(values[1])
	}
	told := false
	for {
		result, err := session.CallTool(ctx, params)
		if err != nil {
			return err
		}
		if waiting, ok := result.Meta["jarvis/waiting"].(map[string]any); ok {
			if !told {
				fmt.Fprintf(out, "Waiting for: tool-gateway answer %v\n", waiting["approval"])
				told = true
				params.Meta["jarvis/hold"] = true
			}
			continue
		}
		var text strings.Builder
		for _, content := range result.Content {
			if part, ok := content.(*mcp.TextContent); ok {
				text.WriteString(part.Text)
			} else {
				fmt.Fprintf(&text, "[%T]", content)
			}
		}
		if result.IsError {
			return errors.New(text.String())
		}
		_, err = fmt.Fprintln(out, gateway.Visible(text.String()))
		return err
	}
}
