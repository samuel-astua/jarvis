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
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"syscall"
	"text/tabwriter"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/samuel-astua/jarvis/services/tool-gateway/internal/gateway"
	"github.com/samuel-astua/jarvis/services/tool-gateway/internal/settings"
	"github.com/samuel-astua/jarvis/services/tool-gateway/internal/state"
)

const usage = `Usage: tool-gateway [-settings FILE] [-user NAME] COMMAND

  serve                     start the gateway
  answer [ID]               answer the calls that wait for you: yes, no, always, or a message
  auto [on [TIME] | off]    show or change auto mode, which approves all your calls; TIME is like 1h
  always                    list the tools that you always approve
  forget AGENT TOOL         ask again before this tool runs

  catalog                   list the servers that can be used, and which ones are on
  tools                     list the tools that the servers offer, and who may use them
  show TOOL                 show everything a tool says about itself
  wait TOOL...              wait up to 10 seconds until the servers offer these tools
  accept TOOL...            show tools and ask whether agents with a rule may use them

  key NAME                  make a new key for an agent or a user; an older one stops working
  call AGENT [TOOL [JSON]]  act as an agent: list its tools or call one
`

// errUsage makes main print the usage.
var errUsage = errors.New("this command does not exist or needs other arguments")

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	if err := run(ctx, os.Args[1:], os.Stdin, os.Stdout); err != nil {
		fmt.Fprintln(os.Stderr, gateway.Visible(err.Error()))
		if errors.Is(err, errUsage) {
			fmt.Fprint(os.Stderr, "\n", usage)
		}
		os.Exit(1)
	}
}

func run(ctx context.Context, arguments []string, in io.Reader, out io.Writer) error {
	flags := flag.NewFlagSet("tool-gateway", flag.ContinueOnError)
	path := flags.String("settings", "tool-gateway.yaml", "settings file")
	user := flags.String("user", "", "who you are; the default is the first user in the settings")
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
	if *user == "" {
		*user = current.Users[0]
	} else if !slices.Contains(current.Users, *user) {
		return fmt.Errorf("the settings have no user named %q", *user)
	}
	me := person{*user, "http://" + current.Listen, folder}
	switch command {
	case "serve":
		if len(values) != 0 {
			return errUsage
		}
		return serve(ctx, *path, current, folder, out)
	case "answer":
		if len(values) > 1 {
			return errUsage
		}
		return answer(ctx, bufio.NewReader(in), out, me, values)
	case "auto":
		return auto(ctx, out, me, values)
	case "always":
		if len(values) != 0 {
			return errUsage
		}
		return listAlways(ctx, out, me)
	case "forget":
		if len(values) != 2 {
			return errUsage
		}
		return forget(ctx, out, me, values[0], values[1])
	case "catalog":
		if len(values) != 0 {
			return errUsage
		}
		return listCatalog(out, current)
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
	case "wait":
		if len(values) == 0 {
			return errUsage
		}
		return waitForTools(ctx, folder, values)
	case "accept":
		if len(values) == 0 {
			return errUsage
		}
		return accept(bufio.NewReader(in), out, folder, values)
	case "key":
		if len(values) != 1 {
			return errUsage
		}
		if _, ok := current.Agents[values[0]]; !ok && !slices.Contains(current.Users, values[0]) {
			return fmt.Errorf("the settings have no agent or user named %q", values[0])
		}
		path, err := folder.NewKey(values[0])
		if err != nil {
			return err
		}
		fmt.Fprintf(out, "The key is in %s\n", path)
		return nil
	case "call":
		if len(values) < 1 || len(values) > 3 {
			return errUsage
		}
		return call(ctx, out, me, values[0], values[1:])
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
	for _, user := range current.Users {
		if known, err := folder.HasKey(user); err != nil {
			return err
		} else if !known {
			if _, err := folder.NewKey(user); err != nil {
				return err
			}
		}
	}
	program, err := os.Executable()
	if err != nil {
		return err
	}
	if program, err = filepath.EvalSymlinks(program); err != nil {
		return err
	}
	g, err := gateway.New(path, filepath.Dir(program), folder, slog.New(slog.NewTextHandler(os.Stderr, nil)))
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
	g.StopWaiting()
	stopping, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := web.Shutdown(stopping); err != nil {
		fmt.Fprintln(out, "Stopped before all calls had finished")
		return web.Close()
	}
	return nil
}

func listCatalog(out io.Writer, current *settings.Settings) error {
	table := tabwriter.NewWriter(out, 0, 0, 2, ' ', 0)
	fmt.Fprintln(table, "SERVER\tON\tFROM\tDESCRIPTION")
	for _, name := range slices.Sorted(maps.Keys(current.Known)) {
		entry, on := current.Known[name], "no"
		if _, ok := current.Servers[name]; ok {
			on = "yes"
		}
		from := entry.Repository
		if entry.Program != "" {
			from = "this repository"
		}
		fmt.Fprintf(table, "%s\t%s\t%s\t%s\n", name, on, from, entry.Description)
	}
	return table.Flush()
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

// waitForTools helps programs that start a gateway and use it right away.
func waitForTools(ctx context.Context, folder *state.Folder, names []string) error {
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	for {
		found, err := folder.Found()
		if err != nil {
			return err
		}
		missing := slices.DeleteFunc(slices.Clone(names), func(name string) bool {
			_, ok := found[name]
			return ok
		})
		if len(missing) == 0 {
			return nil
		}
		select {
		case <-ctx.Done():
			return fmt.Errorf("no server offers %s", strings.Join(missing, ", "))
		case <-time.After(20 * time.Millisecond):
		}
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
	_, err = fmt.Fprintf(out, "%s\n%s\n", title, gateway.Visible(string(content)))
	return err
}
