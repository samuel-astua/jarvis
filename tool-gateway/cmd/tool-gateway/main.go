// tool-gateway is the only way for agents to reach tools. See docs/adr/0010-tool-gateway.md.
package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"maps"
	"net"
	"net/http"
	"os"
	"os/signal"
	"slices"
	"strings"
	"sync"
	"syscall"
	"text/tabwriter"
	"time"
	"unicode"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/samuel-astua/jarvis/tool-gateway/internal/gateway"
	"github.com/samuel-astua/jarvis/tool-gateway/internal/settings"
	"github.com/samuel-astua/jarvis/tool-gateway/internal/state"
)

const usage = `Usage: tool-gateway [-settings FILE] COMMAND

  serve               start the gateway
  tools               list the tools that the servers offer, and who may use them
  show TOOL           show everything a tool says about itself
  accept TOOL...      show tools and ask whether agents with a rule may use them
  key AGENT           make a new key for an agent; an older one stops working
  call [TOOL [JSON]]  act as an agent: list its tools or call one, with the key in TOOL_GATEWAY_KEY
`

// errUsage makes main print the usage.
var errUsage = errors.New("this command does not exist or needs other arguments")

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	if err := run(ctx, os.Args[1:], os.Stdin, os.Stdout); err != nil {
		fmt.Fprintln(os.Stderr, clean(err.Error()))
		if errors.Is(err, errUsage) {
			fmt.Fprint(os.Stderr, "\n", usage)
		}
		os.Exit(1)
	}
}

func run(ctx context.Context, arguments []string, in io.Reader, out io.Writer) error {
	flags := flag.NewFlagSet("tool-gateway", flag.ContinueOnError)
	path := flags.String("settings", "tool-gateway.yaml", "settings file")
	flags.Usage = func() { fmt.Fprint(flags.Output(), usage) }
	if err := flags.Parse(arguments); errors.Is(err, flag.ErrHelp) {
		return nil
	} else if err != nil {
		return err
	}
	command, values := flags.Arg(0), flags.Args()[min(1, flags.NArg()):]
	current, err := settings.Load(*path)
	if err != nil {
		return err
	}
	folder, err := state.Open(current.State)
	if err != nil {
		return err
	}
	switch command {
	case "serve":
		if len(values) != 0 {
			return errUsage
		}
		return serve(ctx, *path, current, folder, out)
	case "tools":
		if len(values) != 0 {
			return errUsage
		}
		return listTools(out, current, folder)
	case "show":
		if len(values) != 1 {
			return errUsage
		}
		_, err := showTool(out, folder, values[0])
		return err
	case "accept":
		if len(values) == 0 {
			return errUsage
		}
		return accept(bufio.NewReader(in), out, folder, values)
	case "key":
		if len(values) != 1 {
			return errUsage
		}
		if _, ok := current.Agents[values[0]]; !ok {
			return fmt.Errorf("the settings have no agent named %q", values[0])
		}
		key, err := folder.NewKey(values[0])
		if err != nil {
			return err
		}
		fmt.Fprintln(out, key)
		return nil
	case "call":
		if len(values) > 2 {
			return errUsage
		}
		return call(ctx, out, current.Listen, values)
	default:
		return errUsage
	}
}

func serve(ctx context.Context, path string, current *settings.Settings, folder *state.Folder, out io.Writer) error {
	release, err := folder.LockGateway()
	if err != nil {
		return err
	}
	defer release()
	g, err := gateway.New(path, folder, slog.New(slog.NewTextHandler(os.Stderr, nil)))
	if err != nil {
		return err
	}
	listener, err := net.Listen("tcp", current.Listen)
	if err != nil {
		return err
	}
	web := &http.Server{Handler: g.Handler(), ReadHeaderTimeout: 10 * time.Second}
	failed := make(chan error, 1)
	go func() { failed <- web.Serve(listener) }()

	// The tool servers stop last, so that calls that are running can finish.
	connected, disconnect := context.WithCancel(context.WithoutCancel(ctx))
	var running sync.WaitGroup
	running.Go(func() { g.Run(connected) })
	defer running.Wait()
	defer disconnect()

	fmt.Fprintf(out, "Listening on http://%s/mcp\n", listener.Addr())
	select {
	case err := <-failed:
		return err
	case <-ctx.Done():
	}
	stopping, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := web.Shutdown(stopping); err != nil {
		fmt.Fprintln(out, "Stopped before all calls had finished")
		return web.Close()
	}
	return nil
}

func listTools(out io.Writer, current *settings.Settings, folder *state.Folder) error {
	found, err := folder.Found()
	if err != nil {
		return err
	}
	accepted, err := folder.Accepted()
	if err != nil {
		return err
	}
	table := tabwriter.NewWriter(out, 0, 0, 2, ' ', 0)
	fmt.Fprintln(table, "TOOL\tSTATUS\tSAYS IT\tRULES")
	for _, name := range slices.Sorted(maps.Keys(found)) {
		var rules []string
		for _, agent := range slices.Sorted(maps.Keys(current.Agents)) {
			if level, ok := current.Agents[agent][name]; ok {
				rules = append(rules, fmt.Sprintf("%s: %s", agent, level))
			}
		}
		tool := found[name]
		fmt.Fprintf(table, "%s\t%s\t%s\t%s\n", name, status(accepted, name, tool), hint(tool.Definition), strings.Join(rules, ", "))
	}
	if err := table.Flush(); err != nil {
		return err
	}
	for _, agent := range slices.Sorted(maps.Keys(current.Agents)) {
		for _, name := range slices.Sorted(maps.Keys(current.Agents[agent])) {
			if _, ok := found[name]; !ok {
				fmt.Fprintf(out, "Warning: %s has a rule for %s, but no server offers it\n", agent, name)
			}
		}
	}
	return nil
}

func status(accepted state.Tools, name string, tool state.Tool) string {
	known, ok := accepted[name]
	switch {
	case !ok:
		return "new"
	case known.Fingerprint != tool.Fingerprint:
		return "changed"
	default:
		return "accepted"
	}
}

// hint repeats what the server claims. It is a help for the owner and never decides anything.
func hint(tool *mcp.Tool) string {
	switch claims := tool.Annotations; {
	case claims == nil:
		return "nothing"
	case claims.ReadOnlyHint:
		return "only reads"
	case claims.DestructiveHint != nil && !*claims.DestructiveHint:
		return "only adds"
	default:
		return "changes or deletes"
	}
}

// accept saves the same copy of a tool that it shows, so a server cannot change it in between.
func accept(in *bufio.Reader, out io.Writer, folder *state.Folder, names []string) error {
	for _, name := range names {
		tool, err := showTool(out, folder, name)
		if err != nil {
			return err
		}
		fmt.Fprintf(out, "Accept %s? [y/N] ", name)
		answer, err := in.ReadString('\n')
		if err != nil && !errors.Is(err, io.EOF) {
			return err
		}
		if answer = strings.ToLower(strings.TrimSpace(answer)); answer != "y" && answer != "yes" {
			fmt.Fprintf(out, "%s was not accepted\n", name)
			continue
		}
		if err := folder.Accept(name, tool); err != nil {
			return err
		}
		fmt.Fprintf(out, "%s is accepted\n", name)
	}
	return nil
}

func showTool(out io.Writer, folder *state.Folder, name string) (state.Tool, error) {
	found, err := folder.Found()
	if err != nil {
		return state.Tool{}, err
	}
	accepted, err := folder.Accepted()
	if err != nil {
		return state.Tool{}, err
	}
	tool, ok := found[name]
	if !ok {
		return state.Tool{}, fmt.Errorf("no server offers a tool named %s", name)
	}
	now := status(accepted, name, tool)
	if now == "changed" {
		if err := printTool(out, "When you accepted it:", accepted[name]); err != nil {
			return state.Tool{}, err
		}
	}
	return tool, printTool(out, fmt.Sprintf("Now (%s):", now), tool)
}

func printTool(out io.Writer, title string, tool state.Tool) error {
	content, err := json.MarshalIndent(tool.Definition, "", "  ")
	if err != nil {
		return err
	}
	_, err = fmt.Fprintf(out, "%s\n%s\n", title, clean(string(content)))
	return err
}

// clean makes hidden characters visible. A server could use them to hide text from the owner.
func clean(text string) string {
	var result strings.Builder
	for _, r := range text {
		if r == '\n' || r == '\t' || unicode.IsGraphic(r) {
			result.WriteRune(r)
		} else {
			fmt.Fprintf(&result, "\\u%04x", r)
		}
	}
	return result.String()
}

type withKey struct{ key string }

func (w withKey) RoundTrip(request *http.Request) (*http.Response, error) {
	request = request.Clone(request.Context())
	request.Header.Set("Authorization", "Bearer "+w.key)
	return http.DefaultTransport.RoundTrip(request)
}

func call(ctx context.Context, out io.Writer, address string, values []string) error {
	key := os.Getenv("TOOL_GATEWAY_KEY")
	if key == "" {
		return errors.New("set TOOL_GATEWAY_KEY to the key of an agent")
	}
	client := mcp.NewClient(&mcp.Implementation{Name: "tool-gateway-call", Version: "0.1.0"}, nil)
	session, err := client.Connect(ctx, &mcp.StreamableClientTransport{
		Endpoint:             "http://" + address + "/mcp",
		HTTPClient:           &http.Client{Transport: withKey{key}},
		DisableStandaloneSSE: true,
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
			fmt.Fprintf(out, "%s: %s\n", tool.Name, clean(tool.Description))
		}
		return nil
	}
	arguments := json.RawMessage("{}")
	if len(values) == 2 {
		arguments = json.RawMessage(values[1])
		if !json.Valid(arguments) {
			return errors.New("the arguments are not valid JSON")
		}
	}
	result, err := session.CallTool(ctx, &mcp.CallToolParams{Name: values[0], Arguments: arguments})
	if err != nil {
		return err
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
	_, err = fmt.Fprintln(out, clean(text.String()))
	return err
}
