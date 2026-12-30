package main

import (
	"context"
	"testing"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"
)

func TestGetTime(t *testing.T) {
	ctx := context.Background()
	server := newServer(func() time.Time { return time.Date(2026, 1, 15, 20, 30, 0, 0, time.UTC) })
	ours, theirs := mcp.NewInMemoryTransports()
	if _, err := server.Connect(ctx, theirs, nil); err != nil {
		t.Fatal(err)
	}
	session, err := mcp.NewClient(&mcp.Implementation{Name: "test", Version: "1"}, nil).Connect(ctx, ours, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = session.Close() }()
	for zone, want := range map[string]string{
		"Asia/Tokyo":       "2026-01-16T05:30:00+09:00",
		"America/New_York": "2026-01-15T15:30:00-05:00",
		"UTC":              "2026-01-15T20:30:00+00:00",
		"":                 "",
		"Local":            "",
		"Mars":             "",
		"../../etc/passwd": "",
	} {
		result, err := session.CallTool(ctx, &mcp.CallToolParams{Name: "get_time", Arguments: map[string]any{"timezone": zone}})
		if err != nil {
			t.Fatal(err)
		}
		text := result.Content[0].(*mcp.TextContent).Text
		if result.IsError != (want == "") || (want != "" && text != want) {
			t.Errorf("%q: got %q", zone, text)
		}
	}
}
