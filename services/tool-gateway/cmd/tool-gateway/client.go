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

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/samuel-astua/jarvis/services/tool-gateway/internal/gateway"
	"github.com/samuel-astua/jarvis/services/tool-gateway/internal/settings"
	"github.com/samuel-astua/jarvis/services/tool-gateway/internal/state"
)

// client sends requests to the running gateway with the key of an agent or the owner.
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

// ownerRequest talks to the part of the gateway that only the owner can use.
func ownerRequest(ctx context.Context, web *http.Client, method, url string, body, into any) error {
	content, err := json.Marshal(body)
	if err != nil {
		return err
	}
	request, err := http.NewRequestWithContext(ctx, method, url, bytes.NewReader(content))
	if err != nil {
		return err
	}
	response, err := web.Do(request)
	if err != nil {
		return fmt.Errorf("cannot reach the gateway: %w", err)
	}
	defer func() { _ = response.Body.Close() }()
	if response.StatusCode != http.StatusOK {
		text, _ := io.ReadAll(io.LimitReader(response.Body, 1000))
		return errors.New(strings.TrimSpace(string(text)))
	}
	return json.NewDecoder(response.Body).Decode(into)
}

// answer shows calls that wait and sends what the owner says. The gateway decides what it means.
func answer(ctx context.Context, in *bufio.Reader, out io.Writer, current *settings.Settings, folder *state.Folder, ids []string) error {
	web, err := client(folder, settings.Owner)
	if err != nil {
		return err
	}
	address := "http://" + current.Listen + "/approvals"
	var waiting []gateway.Approval
	if len(ids) == 0 {
		if err := ownerRequest(ctx, web, "GET", address, nil, &waiting); err != nil {
			return err
		}
		if len(waiting) == 0 {
			fmt.Fprintln(out, "Nothing waits for you")
		}
	}
	for _, id := range ids {
		var approval gateway.Approval
		if err := ownerRequest(ctx, web, "GET", address+"/"+url.PathEscape(id), nil, &approval); err != nil {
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
		fmt.Fprint(out, "yes, no, or tell the agent what to do (Enter leaves it waiting): ")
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
		if err := ownerRequest(ctx, web, "POST", address+"/"+url.PathEscape(approval.ID), said, &answered); err != nil {
			fmt.Fprintf(out, "Not saved: %s\n", err)
			continue
		}
		fmt.Fprintf(out, "%s is %s\n", approval.ID, answered.Status)
	}
	return nil
}

// call acts as an agent. It repeats the call while the gateway says that it must wait.
func call(ctx context.Context, out io.Writer, current *settings.Settings, folder *state.Folder, agent string, values []string) error {
	web, err := client(folder, agent)
	if err != nil {
		return err
	}
	session, err := mcp.NewClient(&mcp.Implementation{Name: "tool-gateway-call", Version: "0.1.0"}, nil).Connect(
		ctx, &mcp.StreamableClientTransport{
			Endpoint: "http://" + current.Listen + "/mcp", HTTPClient: web, DisableStandaloneSSE: true,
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
	params := &mcp.CallToolParams{Name: values[0], Arguments: json.RawMessage("{}"), Meta: mcp.Meta{
		"jarvis/request-id": rand.Text(), "jarvis/chat-id": "command-" + rand.Text(),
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
