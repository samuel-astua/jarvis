// time-server is an MCP server that tells the time.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"time"
	_ "time/tzdata" // Works on computers without a timezone database.

	"github.com/modelcontextprotocol/go-sdk/mcp"
)

type input struct {
	Timezone string `json:"timezone" jsonschema:"IANA name, for example Europe/Paris"`
}

func newServer(now func() time.Time) *mcp.Server {
	server := mcp.NewServer(&mcp.Implementation{Name: "time-server", Version: "0.1.0"}, nil)
	closed := false
	mcp.AddTool(server, &mcp.Tool{
		Name:        "get_time",
		Description: "Get the current date and time in a timezone.",
		Annotations: &mcp.ToolAnnotations{ReadOnlyHint: true, OpenWorldHint: &closed},
	}, func(_ context.Context, _ *mcp.CallToolRequest, in input) (*mcp.CallToolResult, any, error) {
		zone, err := time.LoadLocation(in.Timezone)
		if err != nil || in.Timezone == "" || in.Timezone == "Local" {
			return nil, nil, fmt.Errorf("unknown timezone %q. Use a name such as Europe/Paris", in.Timezone)
		}
		text := now().In(zone).Format("2006-01-02T15:04:05-07:00")
		return &mcp.CallToolResult{Content: []mcp.Content{&mcp.TextContent{Text: text}}}, nil, nil
	})
	return server
}

func main() {
	fixed := flag.String("now", "", "always tell this time, for tests: 2026-01-15T20:30:00Z")
	flag.Parse()
	now := time.Now
	if *fixed != "" {
		moment, err := time.Parse(time.RFC3339, *fixed)
		if err != nil {
			log.Fatal(err)
		}
		now = func() time.Time { return moment }
	}
	if err := newServer(now).Run(context.Background(), &mcp.StdioTransport{}); err != nil {
		log.Fatal(err)
	}
}
